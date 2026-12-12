"""
Iterative Null-space Projection (Ravfogel et al., 2020): repeatedly fits a linear
gender classifier and projects its direction out of the embeddings.

Usage:
    python src/nullspace.py
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression


def fit_nullspace_projector(x, labels, iterations=15, min_acc=0.55):
    """x: (N, dim) numpy array. labels: (N,) binary numpy array.
    Returns (P, log): P is a (dim, dim) projection matrix removing up to
    `iterations` classifier directions; log records probe accuracy at each
    step so you can see when it stops finding removable signal."""
    dim = x.shape[1]
    P = np.eye(dim)
    x_proj = x.copy()
    log = []

    for i in range(iterations):
        if len(np.unique(labels)) < 2:
            break
        clf = LogisticRegression(max_iter=2000)
        clf.fit(x_proj, labels)
        acc = clf.score(x_proj, labels)
        log.append(acc)
        if acc < min_acc:
            # classifier can no longer find the attribute above near-chance;
            # further iterations would just remove noise directions.
            break
        w = clf.coef_[0]
        w = w / (np.linalg.norm(w) + 1e-8)
        P_i = np.eye(dim) - np.outer(w, w)
        P = P_i @ P
        x_proj = x_proj @ P_i.T

    return P, log


def apply_projection(x, P):
    """x: torch.Tensor (N, dim) or (dim,). P: numpy (dim, dim)."""
    P_t = torch.from_numpy(P).float()
    if x.dim() == 1:
        return P_t @ x
    return x @ P_t.T
