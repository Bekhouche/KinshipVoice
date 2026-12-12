"""
Metrics: EER (unique-positive weighted, as in the paper), bootstrap confidence
intervals, EER threshold, trial CSV I/O, and the legacy demographic probe.

Usage:
    python src/evaluate.py
"""
import csv
import os
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split


def compute_eer(scores, labels):
    """scores: higher = more likely genuine kin. labels: 1 = kin, 0 = non-kin."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2)


def compute_eer_weighted(pos_scores, neg_scores):
    """EER computed from separate positive and negative score arrays, where
    each POSITIVE is counted exactly once regardless of how many negatives
    it was paired with -- fixes a real bug (peer review flagged, verified):
    under match_demographics's up-to-3-negatives-per-positive sampling, the
    naive approach of concatenating one row per (positive, negative) pair
    and calling compute_eer duplicates a positive's score once per sampled
    negative, so a positive with 3 eligible negatives contributes 3x to the
    false-reject-rate curve while one with 1 eligible negative contributes
    1x -- weighting the metric by demographic candidate-pool size rather
    than by number of genuine relationships. Here FRR is computed over the
    unique positive scores (one per genuine pair) and FAR over all sampled
    negative scores (which may greatly outnumber positives); this is the
    standard verification convention (target trials counted once,
    non-target trials many-to-one), not a novel metric.

    pos_scores: one score per unique genuine pair.
    neg_scores: one score per sampled negative trial (may be many more than
    len(pos_scores))."""
    pos = np.sort(np.asarray(pos_scores, dtype=np.float64))
    neg = np.sort(np.asarray(neg_scores, dtype=np.float64))
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thresholds = np.unique(np.concatenate([pos, neg]))
    # FRR(tau) = fraction of positives with score < tau (rejected).
    frr = np.searchsorted(pos, thresholds, side="left") / len(pos)
    # FAR(tau) = fraction of negatives with score >= tau (falsely accepted).
    far = (len(neg) - np.searchsorted(neg, thresholds, side="left")) / len(neg)
    idx = int(np.argmin(np.abs(far - frr)))
    return float((far[idx] + frr[idx]) / 2)


def bootstrap_eer_ci_weighted(pos_scores, neg_scores, n_boot=2000, ci=0.95, seed=0):
    """Bootstrap CI for compute_eer_weighted: resamples unique positives and
    sampled negatives independently and with replacement (each population
    resampled at its own size), recomputing the weighted EER each time. Like
    bootstrap_eer_ci, this understates correlation from shared embeddings
    (e.g. the same parent reused as the anchor across several of its own
    negatives, or the same non-kin child reused as a negative across many
    different anchors -- see the family-level cluster bootstrap for a check
    that accounts for the former)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    point = compute_eer_weighted(pos, neg)
    rng = np.random.RandomState(seed)
    n_pos, n_neg = len(pos), len(neg)
    boot_eers = []
    for _ in range(n_boot):
        p = pos[rng.randint(0, n_pos, size=n_pos)]
        ng = neg[rng.randint(0, n_neg, size=n_neg)]
        e = compute_eer_weighted(p, ng)
        if not np.isnan(e):
            boot_eers.append(e)
    if not boot_eers:
        return point, float("nan"), float("nan")
    lo_pct = (1 - ci) / 2 * 100
    hi_pct = (1 + ci) / 2 * 100
    lower, upper = np.percentile(boot_eers, [lo_pct, hi_pct])
    return point, float(lower), float(upper)


def dedupe_positive_scores(scores, labels, positive_ids):
    """Given the concatenated (scores, labels) arrays this codebase's
    scripts already build (positives first duplicated once per sampled
    negative, then negatives), plus a per-trial positive_id aligned the same
    way, return (pos_scores, neg_scores) with positives deduplicated to one
    score per unique positive_id -- the input compute_eer_weighted expects.
    Every trial sharing a positive_id has an identical score (same
    parent/child embeddings), so "first occurrence" is not an arbitrary
    choice among differing values."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    positive_ids = list(positive_ids)
    seen = {}
    for s, pid, lab in zip(scores, positive_ids, labels):
        if lab == 1 and pid not in seen:
            seen[pid] = s
    pos_scores = np.array(list(seen.values()))
    neg_scores = scores[labels == 0]
    return pos_scores, neg_scores


def eer_threshold(scores, labels):
    """The decision threshold tau* at the EER operating point (see
    the paper's Scoring-and-metric equation) -- needed by
    voice_disguise_attack.py to determine whether an attack actually flips a
    trial's decision, not just moves its score."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float(thresholds[idx])


def bootstrap_eer_ci(scores, labels, n_boot=1000, ci=0.95, seed=0):
    """Bootstrap confidence interval on EER: resample trial indices with
    replacement, recompute EER, repeat n_boot times. Returns
    (point_estimate, lower, upper). Resampling is over trials (each
    pos/neg score independently), which understates correlation from
    shared embeddings across trials (e.g. the same parent reused across
    siblings) -- a conservative note, not a fix, since accounting for that
    would need resampling at the family level instead."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    point = compute_eer(scores, labels)
    rng = np.random.RandomState(seed)
    n = len(scores)
    boot_eers = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        e = compute_eer(scores[idx], labels[idx])
        if not np.isnan(e):
            boot_eers.append(e)
    if not boot_eers:
        return point, float("nan"), float("nan")
    lo_pct = (1 - ci) / 2 * 100
    hi_pct = (1 + ci) / 2 * 100
    lower, upper = np.percentile(boot_eers, [lo_pct, hi_pct])
    return point, float(lower), float(upper)


def cluster_bootstrap_eer_ci(scores, labels, cluster_ids, n_boot=2000, ci=0.95, seed=0):
    """Family-level cluster bootstrap: resample whole family clusters with
    replacement (same number of clusters as observed), including every trial
    belonging to each resampled cluster, rather than resampling individual
    trials. This is the more rigorous alternative bootstrap_eer_ci's
    docstring flags as missing -- it accounts for correlation between trials
    that share an embedding (e.g. the same parent scored against several
    negatives, or several sibling pairs from one family)."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    cluster_ids = np.asarray(cluster_ids)
    point = compute_eer(scores, labels)

    clusters = {}
    for i, c in enumerate(cluster_ids):
        clusters.setdefault(c, []).append(i)
    distinct = list(clusters.keys())
    n_clusters = len(distinct)

    rng = np.random.RandomState(seed)
    boot_eers = []
    for _ in range(n_boot):
        sampled = rng.choice(n_clusters, size=n_clusters, replace=True)
        idx = np.concatenate([clusters[distinct[j]] for j in sampled])
        e = compute_eer(scores[idx], labels[idx])
        if not np.isnan(e):
            boot_eers.append(e)
    if not boot_eers:
        return point, float("nan"), float("nan")
    lo_pct = (1 - ci) / 2 * 100
    hi_pct = (1 + ci) / 2 * 100
    lower, upper = np.percentile(boot_eers, [lo_pct, hi_pct])
    return point, float(lower), float(upper)


def cluster_bootstrap_eer_ci_weighted(pos_scores, neg_scores, pos_cluster_ids, neg_cluster_ids,
                                       n_boot=2000, ci=0.95, seed=0):
    """Family-level cluster bootstrap (see cluster_bootstrap_eer_ci), but
    using unique-positive-weighted EER throughout -- necessary whenever
    neg_ratio>1 duplicates a positive's row once per sampled negative, the
    same fix compute_eer_weighted already applies to every headline table.

    Unlike a naive dedupe-then-resample-the-flat-array approach, this keeps
    the two kinds of "duplication" cleanly separate: pos_scores must already
    be deduped to one row per unique positive_id (e.g. via
    dedupe_positive_scores) *before* calling this function, so a positive
    with 3 sampled negatives contributes exactly once per resampled
    occurrence of its own family -- not 3x from construction *and* again
    whenever its family is redrawn. Resampling itself (a family drawn twice
    in one bootstrap iteration contributing its trials twice) is the
    intended cluster-bootstrap mechanism and is deliberately not deduped.

    pos_scores/pos_cluster_ids: one entry per unique positive (already
    deduped), with that positive's own family_id as its cluster.
    neg_scores/neg_cluster_ids: one entry per sampled negative trial (not
    deduped -- negatives pool without dedup, the standard verification
    convention), each tagged with its trial's anchor family_id (matching how
    cluster_bootstrap_eer_ci itself clusters by the anchor's family, not the
    substituted negative child's family)."""
    pos_scores = np.asarray(pos_scores, dtype=np.float64)
    neg_scores = np.asarray(neg_scores, dtype=np.float64)
    pos_cluster_ids = np.asarray(pos_cluster_ids)
    neg_cluster_ids = np.asarray(neg_cluster_ids)
    point = compute_eer_weighted(pos_scores, neg_scores)

    pos_by_cluster, neg_by_cluster = {}, {}
    for i, c in enumerate(pos_cluster_ids):
        pos_by_cluster.setdefault(c, []).append(i)
    for i, c in enumerate(neg_cluster_ids):
        neg_by_cluster.setdefault(c, []).append(i)
    all_clusters = sorted(set(pos_cluster_ids.tolist()) | set(neg_cluster_ids.tolist()))
    n_clusters = len(all_clusters)

    rng = np.random.RandomState(seed)
    boot_eers = []
    for _ in range(n_boot):
        sampled = rng.choice(n_clusters, size=n_clusters, replace=True)
        pos_chunks = [pos_by_cluster[all_clusters[j]] for j in sampled if all_clusters[j] in pos_by_cluster]
        neg_chunks = [neg_by_cluster[all_clusters[j]] for j in sampled if all_clusters[j] in neg_by_cluster]
        if not pos_chunks or not neg_chunks:
            continue
        pos_idx = np.concatenate(pos_chunks)
        neg_idx = np.concatenate(neg_chunks)
        e = compute_eer_weighted(pos_scores[pos_idx], neg_scores[neg_idx])
        if not np.isnan(e):
            boot_eers.append(e)
    if not boot_eers:
        return point, float("nan"), float("nan")
    lo_pct = (1 - ci) / 2 * 100
    hi_pct = (1 + ci) / 2 * 100
    lower, upper = np.percentile(boot_eers, [lo_pct, hi_pct])
    return point, float(lower), float(upper)


def save_trials(path, scores, labels, pair_types=None, extra=None):
    """Persist per-trial (score, label, pair_type, ...) rows to CSV, so
    downstream analysis (bootstrap CIs, per-relation-type breakdown,
    subgroup checks) can be computed post-hoc without re-running any model."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = len(scores)
    fieldnames = ["score", "label"]
    if pair_types is not None:
        fieldnames.append("pair_type")
    extra_keys = list(extra.keys()) if extra else []
    fieldnames += extra_keys
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fieldnames)
        for i in range(n):
            row = [scores[i], int(labels[i])]
            if pair_types is not None:
                row.append(pair_types[i])
            for k in extra_keys:
                row.append(extra[k][i])
            writer.writerow(row)


def load_trials(path, with_positive_id=False):
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    scores = np.array([float(r["score"]) for r in rows])
    labels = np.array([int(r["label"]) for r in rows])
    pair_types = [r.get("pair_type") for r in rows] if rows and "pair_type" in rows[0] else None
    if with_positive_id:
        positive_ids = [r.get("positive_id") for r in rows] if rows and "positive_id" in rows[0] else None
        return scores, labels, pair_types, positive_ids
    return scores, labels, pair_types


def demographic_probe_accuracy(embeddings, labels, test_size=0.3, seed=0):
    """Trains a simple logistic-regression probe to predict a demographic
    attribute (gender, language, or country id) from an embedding. Used to
    check how much demographic info survives in e_res at a given
    disentanglement strength -- lower probe accuracy means less leakage.

    Gender has few categories with plenty of members each, but a many-way
    attribute like language or country id can have singleton classes even
    in a few-hundred-row split (see train.py's country/language probes) --
    sklearn's stratified train_test_split requires every class to have at
    least 2 members, so singleton-class rows are dropped first. This drops
    at most a handful of untestable examples (a class with 1 member can't
    contribute to both a train and a test fold anyway) and does not bias
    the estimate toward any particular class."""
    embeddings = np.asarray(embeddings)
    labels = np.asarray(labels)
    if len(labels) < 10:
        return float("nan")
    counts = Counter(labels.tolist())
    keep_mask = np.array([counts[label] >= 2 for label in labels.tolist()])
    embeddings, labels = embeddings[keep_mask], labels[keep_mask]
    if len(set(labels.tolist())) < 2 or len(labels) < 10:
        return float("nan")
    x_tr, x_te, y_tr, y_te = train_test_split(
        embeddings, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    clf = LogisticRegression(max_iter=1000)
    clf.fit(x_tr, y_tr)
    return float(clf.score(x_te, y_te))
