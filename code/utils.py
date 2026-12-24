import random
import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def reset_peak_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

def get_peak_memory_MB():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024**2
    return 0.0

def compute_flops_thop(model, X_tensor, edge_index):
    n,d=X_tensor.shape; e=edge_index.shape[1]; h=model.input_proj.out_features
    return (n*d*h+n*h*model.out_proj.out_features+len(model.gcn_layers)*(2*n*h*h+2*e*h))/1e9, sum(p.numel() for p in model.parameters())/1e6

def compute_all_metrics(y_true, y_pred, n_classes):
    y_true = y_true.cpu().numpy() if torch.is_tensor(y_true) else y_true
    y_pred = y_pred.cpu().numpy() if torch.is_tensor(y_pred) else y_pred
    per_class_acc, n_c, correct_c = [], [], []
    for c in range(n_classes):
        mask = (y_true == c); total_c = mask.sum()
        if total_c > 0:
            per_class_acc.append((y_pred[mask] == y_true[mask]).sum() / total_c)
            n_c.append(total_c); correct_c.append((y_pred[mask] == y_true[mask]).sum())
        else:
            per_class_acc.append(0.0); n_c.append(0); correct_c.append(0)
    per_class_acc = np.array(per_class_acc)
    n_c = np.array(n_c); correct_c = np.array(correct_c)
    OA = correct_c.sum() / n_c.sum(); AA = per_class_acc[n_c > 0].mean()
    Kappa = cohen_kappa_score(y_true, y_pred)
    return per_class_acc, OA, AA, Kappa
