"""Spatial candidate graph. Edge ordering follows the original implementation."""
import numpy as np
import torch

def build_spatial_graph(valid_idx, H, W, window=5):
    # Convention: edge_index[0] is the central node, edge_index[1] its neighbor.
    # No self-loops here; GCNConv adds them during normalization.
    valid_pixel_idx = np.flatnonzero(valid_idx)
    node_mapping = np.full(H * W, -1, dtype=np.int64)
    node_mapping[valid_pixel_idx] = np.arange(len(valid_pixel_idx))
    rr, cc = np.divmod(valid_pixel_idx, W)
    rows, cols = [], []
    for dr in range(-(window//2), window//2+1):
        for dc in range(-(window//2), window//2+1):
            if dr == 0 and dc == 0:
                continue
            r, c = rr + dr, cc + dc
            inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
            src = np.flatnonzero(inside)
            dst = node_mapping[r[inside] * W + c[inside]]
            keep = dst >= 0
            rows.append(src[keep]); cols.append(dst[keep])
    edge_index = torch.from_numpy(np.stack([np.concatenate(rows), np.concatenate(cols)])).long()
    assert torch.bincount(edge_index[0], minlength=len(valid_pixel_idx)).max() <= window*window-1
    assert not (edge_index[0] == edge_index[1]).any()
    assert torch.unique(edge_index[0] * len(valid_pixel_idx) + edge_index[1]).numel() == edge_index.size(1)
    return edge_index, valid_pixel_idx
