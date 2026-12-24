"""Original full-batch trainers; no console output during epochs."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import ModuleList
from torch_geometric.utils import softmax
from config import NUM_EPOCHS, TAU_S
from model import ImprovedGCN1, WeightedLayer
from sampler import LearnableSampler, compute_edge_metrics, build_neighbor_slots, local_topk_mask, differentiable_topk_gumbel_fast, deterministic_topk
from utils import reset_peak_memory, get_peak_memory_MB, compute_flops_thop, compute_all_metrics

def train_gcn_dynamic_sampling(
    X, y, edge_index, train_mask, val_mask, test_mask, n_classes,
    num_epochs=NUM_EPOCHS, top_k=15, tau=0.3,
    lambda_sparse=1e-3, lambda_l2=1e-4, tau_s=TAU_S,
    hidden_dim=128, use_amp=True, evaluate_test=True, lambda_s=0.01,
    method="DAN_S", seed=42, depth=3, backbone="GCN", corr_mode="signed", anneal=False, hard=True
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = use_amp and device.type == "cuda"

    X_tensor = torch.tensor(X.astype(np.float32), device=device)
    y_tensor = torch.tensor(y, dtype=torch.long, device=device)
    edge_index = edge_index.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    test_mask = test_mask.to(device)
    n_nodes = X_tensor.size(0)

    model = ImprovedGCN1(X.shape[1], hidden_dim, n_classes, num_layers=depth, dropout_rate=0.1).to(device)
    if backbone != "GCN":
        model.gcn_layers = ModuleList([WeightedLayer(hidden_dim, backbone) for _ in range(depth)]).to(device)

    flops_G, params_M = compute_flops_thop(model, X_tensor, edge_index)
    params_sampler_M = sum(p.numel() for p in LearnableSampler(method).parameters() if p.requires_grad) / 1e6

    sampler = LearnableSampler(method).to(device)
    optimizer = torch.optim.Adam(list(model.parameters()) + [p for p in sampler.parameters() if p.requires_grad],
                                 lr=0.003, weight_decay=5e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    reset_peak_memory()
    train_start = time.time()

    # Fixed spectral features: compute edge statistics once per run.
    with torch.no_grad():
        H_edge, edge_corr = compute_edge_metrics(X_tensor, edge_index, tau=tau_s)
        layout = build_neighbor_slots(edge_index, n_nodes, max_degree=max(1,int(torch.bincount(edge_index[0], minlength=n_nodes).max())))
        if corr_mode == "abs": edge_corr = edge_corr.abs()
        if corr_mode == "square": edge_corr = edge_corr.square()

    # Random baseline: one uniform random subgraph per run, reused at evaluation.
    baseline_graph = None
    if method == "Full_24_neighbor":
        baseline_graph = (edge_index, None)
    elif method == "Random_topk":
        generator = torch.Generator(device=device).manual_seed(seed)
        random_scores = torch.rand(edge_index.size(1), device=device, generator=generator)
        selected = local_topk_mask(random_scores, layout, top_k)
        baseline_graph = (edge_index[:, selected], None)

    row_index = edge_index[0]
    def evaluation_graph(a, b):
        if baseline_graph is not None:
            return baseline_graph
        if not hard:
            return edge_index, softmax((a*H_edge-b*edge_corr)/tau,row_index)
        ei, ew, _, _ = deterministic_topk(
            edge_index, X_tensor, a, b, top_k, tau_s,
            edge_metrics=(H_edge, edge_corr), layout=layout)
        return ei, ew

    n_train = int(train_mask.sum().item())
    history = []
    updates = 0
    for epoch in range(num_epochs):
        model.train(); sampler.train()
        optimizer.zero_grad(set_to_none=True)

        alpha, beta = sampler()
        score_sum = X_tensor.new_zeros(())
        entropy_p = X_tensor.new_zeros(())
        l2_reg = X_tensor.new_zeros(())
        if method in ("Full_24_neighbor", "Random_topk"):
            edge_idx_dyn, weights_dyn = baseline_graph
        else:
            edge_idx_dyn, weights_dyn, p_dyn, H_edge_dyn, edge_corr_dyn = \
                differentiable_topk_gumbel_fast(
                    edge_index, edge_corr, H_edge, alpha, beta, top_k, (tau*(0.05/tau)**(epoch/max(1,num_epochs-1)) if anneal else tau), hard=hard,
                    layout=layout, stochastic=not method.endswith("deterministic"))
            entropy_p = -(p_dyn * torch.log(p_dyn + 1e-12)).sum() / n_nodes
            score_sum = (weights_dyn * (alpha * H_edge_dyn - beta * edge_corr_dyn)).sum() / n_nodes
            l2_reg = lambda_l2 * (sampler.log_alpha**2 + sampler.log_beta**2).sum()

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = model(X_tensor, edge_idx_dyn, edge_weight=weights_dyn)
            loss_sup = F.cross_entropy(out[train_mask], y_tensor[train_mask])
            loss = loss_sup - lambda_s * score_sum + lambda_sparse * entropy_p + l2_reg

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        updates += 1

        epoch_sup = loss_sup.item()
        epoch_total = loss.item()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval(); sampler.eval()
            with torch.no_grad():
                a, b = sampler()
                ei, ew = evaluation_graph(a, b)
                pred = model(X_tensor, ei, edge_weight=ew).argmax(1)
                train_oa = (pred[train_mask] == y_tensor[train_mask]).float().mean().item()
                val_oa = (pred[val_mask] == y_tensor[val_mask]).float().mean().item()
                history.append(dict(epoch=epoch+1, loss_sup=epoch_sup, loss_total=epoch_total,
                                    optimizer_steps=updates, train_OA=train_oa, val_OA=val_oa,
                                    val_loss=F.cross_entropy(model(X_tensor, ei, edge_weight=ew)[val_mask], y_tensor[val_mask]).item()))

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.time() - train_start
    peak_mem_MB = get_peak_memory_MB()

    model.eval(); sampler.eval()
    with torch.no_grad():
        if device.type == "cuda": torch.cuda.synchronize()
        infer_start = time.perf_counter()
        alpha, beta = sampler()

        edge_idx_val, weights_val = evaluation_graph(alpha, beta)
        out_val = model(X_tensor, edge_idx_val, edge_weight=weights_val)
        if device.type == "cuda": torch.cuda.synchronize()
        infer_time = time.perf_counter()-infer_start
        pred_val = out_val.argmax(dim=1)
        per_class_val, OA_val, AA_val, Kappa_val = compute_all_metrics(
            y_tensor[val_mask], pred_val[val_mask], n_classes)

        pred_test = None
        OA_test = AA_test = Kappa_test = per_class_test = None
        if evaluate_test:
            # Same deterministic graph and predictions for validation and test.
            pred_test = pred_val
            per_class_test, OA_test, AA_test, Kappa_test = compute_all_metrics(
                y_tensor[test_mask], pred_test[test_mask], n_classes)

    return dict(
        OA_val=OA_val, OA_test=OA_test, AA_test=AA_test, Kappa_test=Kappa_test,
        per_class_test=per_class_test,
        train_time=train_time, peak_mem_MB=peak_mem_MB,
        params_M=params_M, params_sampler_M=params_sampler_M, flops_G=flops_G,
        pred_test=pred_test, pred_all=pred_val, model=model, sampler=sampler,
        history=history, infer_time=infer_time, selected_edges=edge_idx_val.size(1),
    )

def train_gcn(X, y, edge_index, train_mask, val_mask, test_mask, n_classes, depth=3, num_epochs=NUM_EPOCHS, evaluate_test=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    x = torch.as_tensor(X, device=device)
    y = torch.as_tensor(y, dtype=torch.long, device=device)
    ei = edge_index.to(device)
    tr, va, te = [m.to(device) for m in (train_mask, val_mask, test_mask)]
    model = ImprovedGCN1(X.shape[1], 128, n_classes, num_layers=depth, dropout_rate=0.1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=5e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    params_M = sum(p.numel() for p in model.parameters()) / 1e6
    # Same analytical GCNConv counting convention as the DAN-S THOP hook.
    # Linear projections included; normalization/activation operations excluded.
    N, E = x.size(0), ei.size(1)
    flops_G = (N*X.shape[1]*128 + N*128*n_classes + len(model.gcn_layers)*(2*N*128*128 + 2*E*128))/1e9
    reset_peak_memory()
    if amp: torch.cuda.synchronize()
    start = time.time()
    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            out = model(x, ei)
            loss = F.cross_entropy(out[tr], y[tr])
        scaler.scale(loss).backward()
        scaler.step(optimizer); scaler.update()
        if epoch == 0 or (epoch+1)%10 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(x, ei).argmax(1)
                train_oa = (pred[tr]==y[tr]).float().mean().item()
                val_oa = (pred[va]==y[va]).float().mean().item()

    if amp: torch.cuda.synchronize()
    train_time = time.time()-start
    peak_mem_MB = get_peak_memory_MB()
    model.eval()
    with torch.no_grad():
        if amp: torch.cuda.synchronize()
        t_infer = time.perf_counter()
        pred = model(x, ei).argmax(1)
        if amp: torch.cuda.synchronize()
        infer_time = time.perf_counter() - t_infer
        _, OA_val, _, _ = compute_all_metrics(y[va], pred[va], n_classes)
        per_class = OA = AA = Kappa = None
        if evaluate_test:
            per_class, OA, AA, Kappa = compute_all_metrics(y[te], pred[te], n_classes)
    return dict(OA_val=OA_val, OA_test=OA, AA_test=AA, Kappa_test=Kappa,
                per_class_test=per_class, train_time=train_time, peak_mem_MB=peak_mem_MB,
                params_M=params_M, flops_G=flops_G, pred_test=pred if evaluate_test else None, pred_all=pred, infer_time=infer_time, selected_edges=E, model=model)
