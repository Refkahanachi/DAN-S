"""Differentiable sampling, spectral score and local selection."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax

class LearnableSampler(nn.Module):
    def __init__(self, method="DAN_S"):
        super().__init__()
        self.method = method
        self.log_alpha = nn.Parameter(torch.zeros(1))
        self.log_beta  = nn.Parameter(torch.zeros(1))
        if method not in ("DAN_S", "Learned_score_deterministic"):
            self.requires_grad_(False)
    def forward(self):
        if self.method == "Entropy_alone":
            return self.log_alpha.new_ones(1), self.log_beta.new_zeros(1)
        if self.method == "Correlation_alone":
            return self.log_alpha.new_zeros(1), self.log_beta.new_ones(1)
        if self.method.startswith("Fixed_score"):
            return self.log_alpha.new_full((1,), 0.5), self.log_beta.new_full((1,), 0.5)
        a = F.softplus(self.log_alpha); b = F.softplus(self.log_beta)
        norm = a + b + 1e-8
        return a/norm, b/norm

def compute_edge_metrics(x, edge_index, tau=0.5, chunk_size=32768):
    row, col = edge_index
    sim_cos = x.new_empty(row.numel())
    edge_corr = x.new_empty(row.numel())
    for start in range(0, row.numel(), chunk_size):
        stop = min(start + chunk_size, row.numel())
        feats_row, feats_col = x[row[start:stop]], x[col[start:stop]]
        sim_cos[start:stop] = F.cosine_similarity(feats_row, feats_col, dim=1)
        fr = feats_row - feats_row.mean(dim=1, keepdim=True)
        fc = feats_col - feats_col.mean(dim=1, keepdim=True)
        num = (fr * fc).sum(dim=1)
        den = torch.sqrt((fr**2).sum(dim=1) * (fc**2).sum(dim=1) + 1e-12)
        edge_corr[start:stop] = (num / den).clamp(-1.0, 1.0)
    p_ij = softmax(sim_cos / (tau + 1e-8), row)
    H_edge = -p_ij * torch.log(p_ij + 1e-12)
    return H_edge, edge_corr

def build_neighbor_slots(edge_index, num_nodes, max_degree=24):
    # One fixed slot per candidate edge; preprocessing only.
    row = edge_index[0]
    order = torch.argsort(row, stable=True)
    counts = torch.bincount(row, minlength=num_nodes)
    if counts.max().item() > max_degree:
        raise ValueError("Degree exceeds spatial window capacity")
    starts = counts.cumsum(0) - counts
    ranks = torch.arange(row.numel(), device=row.device) - starts[row[order]]
    slots = torch.empty_like(row)
    slots[order] = row[order] * max_degree + ranks
    return slots, num_nodes, max_degree

def local_topk_mask(values, layout, top_k):
    slots, n, P = layout
    if top_k <= 0:
        return torch.zeros_like(values, dtype=torch.bool)
    padded = values.new_full((n * P,), -torch.inf)
    padded[slots] = values.detach()
    padded = padded.view(n, P)
    # Independent Top-K per node, not a global edge sort.
    idx = padded.topk(min(top_k, P), dim=1, sorted=False).indices
    mask = torch.zeros_like(padded, dtype=torch.bool)
    mask.scatter_(1, idx, True)
    return mask.flatten()[slots]

def differentiable_topk_gumbel_fast(edge_index, edge_corr, H_edge, alpha, beta,
                                    top_k=15, tau=0.5, hard=True, layout=None, stochastic=True):
    row = edge_index[0]
    score = alpha * H_edge - beta * edge_corr
    g = -torch.empty_like(score).exponential_().log() if stochastic else 0.0
    p = softmax((score + g) / (tau + 1e-12), row)
    if hard:
        if layout is None:
            layout = build_neighbor_slots(edge_index, int(row.max()) + 1)
        mask = local_topk_mask(p, layout, top_k)
        weights = mask.to(p.dtype) + (p - p.detach())
    else:
        weights = p
    return edge_index, weights, p, H_edge, edge_corr

def deterministic_topk(edge_index, x, alpha, beta, top_k=15, tau=0.5,
                       edge_metrics=None, layout=None):
    edge_index = edge_index.to(x.device)
    H_edge, edge_corr = (compute_edge_metrics(x, edge_index, tau)
                         if edge_metrics is None else edge_metrics)
    if layout is None:
        layout = build_neighbor_slots(edge_index, x.size(0))
    score = alpha * H_edge - beta * edge_corr
    selected = local_topk_mask(score, layout, top_k)
    return (edge_index[:, selected], torch.ones_like(score[selected]),
            H_edge[selected], edge_corr[selected])
