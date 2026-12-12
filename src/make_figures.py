"""
Figures of the paper (DET curves, stratified score distributions, diversity) in figures/.

Usage:
    python src/make_figures.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_curve

from evaluate import dedupe_positive_scores, load_trials

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
TRIALS_DIR = os.path.join(RESULTS_DIR, "trials")
SPLITS_CSV = os.path.join(ROOT, "data", "kinship_voice_pairs.csv")
FIG_DIR = os.path.join(ROOT, "figures")

PROBIT_TICKS = [0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999]


def det_axis_labels(ax):
    ticks = norm.ppf(PROBIT_TICKS)
    labels = [f"{p*100:g}" for p in PROBIT_TICKS]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    lo, hi = norm.ppf(0.001), norm.ppf(0.999)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)


def plot_det(ax, path, label, **kwargs):
    scores, labels, _, positive_ids = load_trials(path, with_positive_id=True)
    if positive_ids is not None:
        # Unique-positive-weighted, matching the EER this paper reports
        # (Section experiments-protocol) rather than the naive curve a
        # duplicated-positive trial file would otherwise produce.
        pos, neg = dedupe_positive_scores(scores, labels, positive_ids)
        scores = np.concatenate([pos, neg])
        labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    eps = 1e-4
    fpr_c = np.clip(fpr, eps, 1 - eps)
    fnr_c = np.clip(fnr, eps, 1 - eps)
    x, y = norm.ppf(fpr_c), norm.ppf(fnr_c)
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2
    ax.plot(x, y, label=f"{label} (EER={eer:.3f})", **kwargs)
    ax.plot(norm.ppf(np.clip(eer, eps, 1 - eps)), norm.ppf(np.clip(eer, eps, 1 - eps)),
             "o", color=kwargs.get("color", None), markersize=4)


def fig_det(matched=False):
    """matched=True plots the primary-protocol trial files instead of the
    legacy ones. The demographics-only curve is omitted for the matched
    protocol: that baseline is structurally degenerate there (every negative
    is constructed to match the positive's country/language, so a
    metadata-only classifier has nothing left to discriminate on), not a
    curve worth plotting."""
    tag = "_matched" if matched else ""
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    diag = norm.ppf(np.clip(np.linspace(0.001, 0.999, 100), 1e-4, 1 - 1e-4))
    ax.plot(diag, diag, "--", color="gray", linewidth=0.8, label="_nolegend_")

    plot_det(ax, os.path.join(TRIALS_DIR, f"zero_shot_cosine{tag}_redimnet_test_pc.csv"),
              "Zero-shot cosine", color="tab:blue")
    plot_det(ax, os.path.join(TRIALS_DIR, f"full_variance{tag}_redimnet_test_pc.csv"),
              "Ours (variance+scale)", color="tab:orange")
    if not matched:
        plot_det(ax, os.path.join(TRIALS_DIR, "demographics_only_ecapa_test_pc.csv"),
                  "Demographics-only", color="tab:green")
    plot_det(ax, os.path.join(TRIALS_DIR, f"permuted_null{tag}_redimnet_test_pc.csv"),
              "Permuted null", color="tab:red")

    det_axis_labels(ax)
    ax.set_xlabel("False Accept Rate (%)")
    ax.set_ylabel("False Reject Rate (%)")
    ax.legend(fontsize=7, loc="upper right")
    title = "Test-set DET curves (probit scale)" + (", matched protocol" if matched else "")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, f"det_curves{tag}.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def fig_stratified():
    from pairs_dataset import PairSet, build_label_encoders, load_rows as load_pair_rows
    import torch
    import torch.nn.functional as F

    rows = load_pair_rows()
    embeddings = {k: v.float() for k, v in torch.load(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "embeddings_redimnet.pt")).items()}
    gender_enc, lang_enc = build_label_encoders(rows)
    pair_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=0)
    pairs = pair_set.parent_child_pairs(neg_ratio=1)

    parent_emb = torch.stack([p["parent_emb"] for p in pairs])
    child_emb = torch.stack([p["child_emb"] for p in pairs])
    neg_child_emb = torch.stack([p["neg_child_emb"] for p in pairs])
    pos_scores = F.cosine_similarity(parent_emb, child_emb, dim=-1).numpy()
    neg_scores = F.cosine_similarity(parent_emb, neg_child_emb, dim=-1).numpy()

    pos_same = np.array([p["parent_country"] == p["child_country"] and
                          p["parent_language"] == p["child_language"] for p in pairs])
    neg_same = np.array([p["parent_country"] == p["neg_child_country"] and
                          p["parent_language"] == p["neg_child_language"] for p in pairs])

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharex=True, sharey=True)
    bins = np.linspace(-0.4, 1.0, 40)
    for ax, mask_pos, mask_neg, title in (
        (axes[0], ~pos_same, ~neg_same, "Different country or language"),
        (axes[1], pos_same, neg_same, "Same country and language"),
    ):
        ax.hist(pos_scores[mask_pos], bins=bins, alpha=0.6, density=True, label="Genuine (kin)", color="tab:blue")
        ax.hist(neg_scores[mask_neg], bins=bins, alpha=0.6, density=True, label="Non-kin", color="tab:red")
        ax.set_title(f"{title}\n(n_pos={mask_pos.sum()}, n_neg={mask_neg.sum()})", fontsize=8)
        ax.set_xlabel("Cosine similarity")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=7)
    fig.suptitle("Zero-shot cosine (ReDimNet, test split) score distributions", fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "stratified_scores.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def fig_diversity():
    with open(SPLITS_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    countries, languages = [], []
    for r in rows:
        for role in ("parent", "child"):
            c = r.get(f"{role}_country_iso") or ""
            l = r.get(f"{role}_language_iso") or ""
            # A handful of annotator entries list more than one language for
            # the same person (e.g. "ne,en" for a bilingual speaker) -- each
            # constituent language is counted as its own mention rather than
            # the joined string being treated as one distinct value, matching
            # the language breakdown already stated in the paper.
            if c:
                countries.extend(c.split(","))
            if l:
                languages.extend(l.split(","))

    def top_n(values, n=10):
        counts = {}
        for v in values:
            v = v.strip()
            counts[v] = counts.get(v, 0) + 1
        items = sorted(counts.items(), key=lambda kv: -kv[1])[:n]
        total = len(values)
        return [k for k, _ in items], [100 * v / total for _, v in items]

    c_labels, c_pct = top_n(countries)
    l_labels, l_pct = top_n(languages)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    axes[0].barh(range(len(c_labels))[::-1], c_pct, color="tab:blue")
    axes[0].set_yticks(range(len(c_labels))[::-1])
    axes[0].set_yticklabels(c_labels, fontsize=8)
    axes[0].set_xlabel("% of person-slots")
    axes[0].set_title("Top-10 countries (ISO)", fontsize=9)

    axes[1].barh(range(len(l_labels))[::-1], l_pct, color="tab:orange")
    axes[1].set_yticks(range(len(l_labels))[::-1])
    axes[1].set_yticklabels(l_labels, fontsize=8)
    axes[1].set_xlabel("% of person-slots")
    axes[1].set_title("Top-10 languages (ISO)", fontsize=9)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "diversity.pdf")
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    fig_det(matched=False)
    fig_det(matched=True)
    fig_stratified()  # legacy-protocol only: the same-country/language split it visualizes
                       # is structurally degenerate under the matched protocol (see fig_det's docstring)
    fig_diversity()  # corpus-level metadata stats, unaffected by the family_id/split fixes
