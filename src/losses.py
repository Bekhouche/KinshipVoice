"""
Losses of the exploratory architecture: anti-collapse terms (reconstruction,
variance floor with scale penalty) and the Stage 2 margin loss on hyperbolic scores.

Usage:
    python src/losses.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperbolic import entailment_energy, poincare_distance

CE = nn.CrossEntropyLoss()


def reconstruction_loss(out, x):
    """Auxiliary term preventing e_res from collapsing under adversarial
    pressure (see model.DisentangleBottleneck docstring)."""
    return F.mse_loss(out["x_recon"], x)


def scale_penalty_loss(e_res, target_norm_sq):
    """Direct L2 penalty pulling e_res's squared magnitude toward
    target_norm_sq. Added alongside variance_preservation_loss because the
    adversarial gradient-reversal game has no inherent mechanism keeping
    e_res's scale bounded (confirmed empirically: e_res std exploded from
    ~3.6 to 76-250 within 8 epochs at default settings) -- unlike
    reconstruction_loss, which bounds scale for free by requiring e_res (+
    e_demo) to reconstruct x's actual, bounded magnitude."""
    return (e_res.pow(2).sum(dim=-1) - target_norm_sq).pow(2).mean()


def variance_preservation_loss(e_res, target_std=5.0, eps=1e-4):
    """VICReg-style (Bardes et al. 2022) anti-collapse alternative to
    reconstruction: penalize per-dimension batch std falling below a target,
    without requiring e_res to retain enough information to reconstruct the
    *whole* input embedding. Hypothesis (see README.md "What's still open"):
    whole-embedding reconstruction may force e_res to keep irrelevant
    nuisance variation alongside kinship-relevant signal; this keeps e_res
    "alive" (non-collapsed) without that side effect."""
    std = torch.sqrt(e_res.var(dim=0) + eps)
    return F.relu(target_std - std).mean()


def demographic_losses(out, gender_labels, lang_labels):
    """Standard CE on the demographic branch (should predict well) plus CE
    on the adversarial branch (gradient-reversed, so minimizing this loss
    during backprop actually pushes e_res to be *worse* at predicting
    demographics -- the GRL layer flips the gradient sign automatically)."""
    demo_loss = CE(out["gender_logits"], gender_labels) + CE(out["lang_logits"], lang_labels)
    adv_loss = CE(out["adv_gender_logits"], gender_labels) + CE(out["adv_lang_logits"], lang_labels)
    return demo_loss, adv_loss


def cosine_contrastive_loss(anchor, pos, neg, margin=0.3):
    """Used for zero-shot-cosine reproduction / disentangle-only ablations:
    pull genuine kin pairs together, push sampled non-kin pairs apart, in
    plain cosine-similarity space."""
    pos_sim = F.cosine_similarity(anchor, pos, dim=-1)
    neg_sim = F.cosine_similarity(anchor, neg, dim=-1)
    return F.relu(margin - pos_sim + neg_sim).mean()


def entailment_cone_loss(parent_hyp, child_hyp, neg_child_hyp, K=0.1, c=1.0, margin=0.3):
    """Ganea et al. 2018-style cone loss: minimize energy for true
    (parent -> child) pairs, and push energy for (parent -> unrelated_child)
    pairs above a margin."""
    pos_energy = entailment_energy(parent_hyp, child_hyp, K=K, c=c)
    neg_energy = entailment_energy(parent_hyp, neg_child_hyp, K=K, c=c)
    return pos_energy.mean() + F.relu(margin - neg_energy).mean()


def symmetric_hyperbolic_loss(a_hyp, b_hyp, neg_b_hyp, c=1.0, margin=0.5):
    """For sibling pairs (no parent/child order): pull true sibling pairs
    together and push non-sibling pairs apart in Poincare distance."""
    pos_dist = poincare_distance(a_hyp, b_hyp, c=c)
    neg_dist = poincare_distance(a_hyp, neg_b_hyp, c=c)
    return pos_dist.mean() + F.relu(margin - neg_dist).mean()


def probe_accuracy(logits, labels):
    preds = logits.argmax(dim=-1)
    return (preds == labels).float().mean().item()
