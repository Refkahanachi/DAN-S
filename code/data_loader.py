"""Read the original MATLAB images and the published NPZ partitions."""
from pathlib import Path
import hashlib
import numpy as np
import torch
import scipy.io as io
from sklearn.preprocessing import StandardScaler
from config import DATASETS, SPLIT_FOLDERS

ALIASES = {"ip": ("IP", "IndianPines"), "pu": ("PU", "PaviaUniversity"), "sa": ("Salinas", "SA")}

def load_dataset(name, data_root):
    cfg = DATASETS[name]
    H, W = cfg["H"], cfg["W"]
    bases = [Path(data_root)/a for a in ALIASES[name]] + [Path(data_root)]
    data_dir = next((p for p in bases if (p/cfg["gt"]).is_file() and (p/cfg["data"]).is_file()), None)
    if data_dir is None:
        raise FileNotFoundError(f"Missing {cfg['data']} or {cfg['gt']} in {bases}")
    gt = io.loadmat(data_dir/cfg["gt"])[cfg["gt_key"]]
    image = io.loadmat(data_dir/cfg["data"])[cfg["data_key"]]
    if gt.shape != (H,W) or image.shape[:2] != (H,W):
        raise ValueError(f"Unexpected data dimensions: {gt.shape}, {image.shape}")
    gt = gt.reshape(-1)
    valid = gt != 0
    # Match the original transductive protocol: normalize ALL image pixels, then filter.
    X = StandardScaler().fit_transform(image.reshape(H*W, -1))[valid].astype(np.float32)
    y = gt[valid].astype(np.int64)-1
    pix = np.flatnonzero(valid)
    nc = len(np.unique(y))
    if not np.array_equal(np.unique(y), np.arange(nc)):
        raise ValueError("Expected consecutive class labels starting at 1.")
    return H, W, gt, X, y, nc, valid, pix

def load_split(name, seed, splits_root, pix, y, allow_flat=False):
    """The data are never resplit. Validate mapping and partition, and retain SHA-256."""
    base = Path(splits_root)
    filename = f"split_seed{seed}.npz"
    candidates = [base/SPLIT_FOLDERS[name]/filename]
    if allow_flat:
        candidates += [base/filename]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing published split. Expected one of {candidates}")
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["valid_pixel_idx"], pix):
            raise ValueError(f"Pixel ordering mismatch: {path}")
        if "seed" in z and int(z["seed"]) != seed:
            raise ValueError(f"Seed metadata mismatch: {path}")
        split_seed = int(z["split_seed"]) if "split_seed" in z else None
        ids = tuple(z[k].copy() for k in ("train_idx","val_idx","test_idx"))
    if any(i.ndim != 1 or i.dtype.kind not in "iu" or not len(i) for i in ids):
        raise ValueError(f"Invalid index arrays: {path}")
    if not np.array_equal(np.sort(np.concatenate(ids)), np.arange(len(pix))):
        raise ValueError(f"Not a disjoint complete partition: {path}")
    masks = []
    for idx in ids:
        mask = torch.zeros(len(pix), dtype=torch.bool)
        mask[idx.astype(np.int64)] = True
        masks.append(mask)
    return dict(ids=ids,masks=masks,path=str(path),split_seed=split_seed,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
