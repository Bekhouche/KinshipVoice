"""
Demographic probes reported in the paper: each test clip counted once, canonical
ISO labels, logistic regression with five-fold cross-validation grouped by family,
and the majority-class rate.

Usage:
    python src/probe_fixed.py
"""
from collections import Counter

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def _first(code):
    return (code or "").split(",")[0].strip().lower()


def unique_test_clips(test_pc, embeddings, rows):
    """Returns (paths, raw embedding matrix, labels dict, family ids) for the
    clips of the matched test trials, each clip once."""
    path_by_id = {id(v): k for k, v in embeddings.items()}
    meta = {}
    for r in rows:
        for role in ("parent", "child"):
            p = r.get(f"{role}_audio_path")
            if p and p not in meta:
                meta[p] = {"gender": (r.get(f"{role}_gender") or "").strip().upper()[:1],
                           "language": _first(r.get(f"{role}_language_iso")),
                           "country": _first(r.get(f"{role}_country_iso")),
                           "family": r.get("family_id", "")}
    seen, paths = set(), []
    for p in test_pc:
        for key in ("parent_emb", "child_emb"):
            path = path_by_id.get(id(p[key]))
            if path is not None and path not in seen:
                seen.add(path)
                paths.append(path)
    x = torch.stack([embeddings[p] for p in paths]).float()
    labels = {a: np.array([meta[p][a] for p in paths]) for a in ("gender", "language", "country")}
    groups = np.array([meta[p]["family"] for p in paths])
    return paths, x, labels, groups


def probe(x, y, groups, seed=0, n_splits=5):
    keep = np.array([c >= n_splits for c in (Counter(y.tolist())[v] for v in y.tolist())]) & (y != "")
    x, y, groups = x[keep], y[keep], groups[keep]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, majs = [], []
    for tr, te in cv.split(x, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        clf.fit(x[tr], y[tr])
        accs.append(float((clf.predict(x[te]) == y[te]).mean()))
        maj = Counter(y[tr].tolist()).most_common(1)[0][0]
        majs.append(float((y[te] == maj).mean()))
    return {"acc": float(np.mean(accs)), "acc_sd": float(np.std(accs)),
            "majority": float(np.mean(majs)), "n_clips": int(len(y)),
            "n_classes": int(len(set(y.tolist())))}


def fixed_probes(test_pc, embeddings, rows, transform=None, seed=0):
    """transform: callable on a float tensor (N, D) -> tensor/array, or None for raw."""
    _, x, labels, groups = unique_test_clips(test_pc, embeddings, rows)
    with torch.no_grad():
        z = x if transform is None else transform(x)
    z = z.detach().numpy() if torch.is_tensor(z) else np.asarray(z)
    return {a: probe(z, labels[a], groups, seed=seed) for a in ("gender", "language", "country")}
