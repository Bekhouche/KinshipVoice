"""
Trains and evaluates one system on frozen embeddings: the Euclidean affine baseline,
the exploratory disentanglement + hyperbolic architecture (full), or one of its stages
(disentangle_only, hyperbolic_only). Writes results/<config>_<frontend>[_matched].json
and the per-trial scores in results/trials/.

Usage:
    python src/train.py [--config] [--frontend] [--epochs] [--disentangle-epochs] [--lr] [--grl-lambda] [--recon-weight] [--anti-collapse] [--weight-decay] [--neg-ratio] [--match-demographics] [--seed]
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from evaluate import (
    compute_eer, compute_eer_weighted, dedupe_positive_scores, demographic_probe_accuracy, save_trials,
)
from model import DisentangleBottleneck, EuclideanAsymmetricAffine, HyperbolicProjector
from losses import (
    cosine_contrastive_loss, demographic_losses, entailment_cone_loss, reconstruction_loss,
    scale_penalty_loss, symmetric_hyperbolic_loss, variance_preservation_loss,
)
from pairs_dataset import PairSet, build_country_encoder, build_label_encoders, load_rows, norm, stack

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

EMB_DIM = 192  # set at runtime in main() from the chosen front end's embedding cache


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(n, batch_size, rng):
    idx = list(range(n))
    rng.shuffle(idx)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def load_embeddings(frontend):
    cache_path = os.path.join(CACHE_DIR, f"embeddings_{frontend}.pt")
    raw = torch.load(cache_path)
    return {k: v.float() for k, v in raw.items()}


def build_sib_tensors(sib_pairs):
    return {
        "a_emb": stack("a_emb", sib_pairs),
        "b_emb": stack("b_emb", sib_pairs),
        "neg_b_emb": stack("neg_b_emb", sib_pairs),
    }


def score_siblings(config, sib_t, disentangler=None, hyp_model=None):
    """Siblings are unordered (Section methodology-stage2), so always scored
    symmetrically -- cosine on raw/residual embeddings, or symmetric Poincare
    distance for configs that trained a hyperbolic projector. Reuses whatever
    model was trained on parent-child pairs (a transfer test, not separate
    training -- justified by the small sibling sample, see the paper)."""
    from hyperbolic import poincare_distance
    with torch.no_grad():
        if config in ("zero_shot_cosine", "euclidean_affine"):
            pos = F.cosine_similarity(sib_t["a_emb"], sib_t["b_emb"], dim=-1)
            neg = F.cosine_similarity(sib_t["a_emb"], sib_t["neg_b_emb"], dim=-1)
        elif config == "disentangle_only":
            a_res = disentangler(sib_t["a_emb"])["e_res"]
            b_res = disentangler(sib_t["b_emb"])["e_res"]
            n_res = disentangler(sib_t["neg_b_emb"])["e_res"]
            pos = F.cosine_similarity(a_res, b_res, dim=-1)
            neg = F.cosine_similarity(a_res, n_res, dim=-1)
        elif config == "hyperbolic_only":
            a_hyp = hyp_model(sib_t["a_emb"])
            b_hyp = hyp_model(sib_t["b_emb"])
            n_hyp = hyp_model(sib_t["neg_b_emb"])
            pos = -poincare_distance(a_hyp, b_hyp)
            neg = -poincare_distance(a_hyp, n_hyp)
        elif config == "full":
            a_res = disentangler(sib_t["a_emb"])["e_res"]
            b_res = disentangler(sib_t["b_emb"])["e_res"]
            n_res = disentangler(sib_t["neg_b_emb"])["e_res"]
            a_hyp = hyp_model(a_res)
            b_hyp = hyp_model(b_res)
            n_hyp = hyp_model(n_res)
            pos = -poincare_distance(a_hyp, b_hyp)
            neg = -poincare_distance(a_hyp, n_hyp)
        else:
            raise ValueError(config)
    scores = torch.cat([pos, neg]).numpy()
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    return scores, labels


def build_pc_tensors(pc_pairs, country_enc=None):
    out = {
        "parent_emb": stack("parent_emb", pc_pairs),
        "child_emb": stack("child_emb", pc_pairs),
        "neg_child_emb": stack("neg_child_emb", pc_pairs),
        "parent_gender": torch.tensor([p["parent_gender"] for p in pc_pairs]),
        "child_gender": torch.tensor([p["child_gender"] for p in pc_pairs]),
        "parent_lang": torch.tensor([p["parent_lang"] for p in pc_pairs]),
        "child_lang": torch.tensor([p["child_lang"] for p in pc_pairs]),
    }
    # country is not one of Stage 1's adversarial targets (only gender/language
    # are) -- encoded only when a country_enc is supplied, so callers that
    # don't need the country-leakage probe (most of them) pay no extra cost.
    if country_enc is not None:
        out["parent_country"] = torch.tensor(
            [country_enc.encode(norm(p["parent_country"])) for p in pc_pairs])
        out["child_country"] = torch.tensor(
            [country_enc.encode(norm(p["child_country"])) for p in pc_pairs])
    return out


def train_disentangler(train_t, num_genders, num_langs, epochs, lr, grl_lambda, seed,
                        recon_weight=1.0, probe_fn=None, anti_collapse="reconstruction",
                        weight_decay=0.0):
    """Trains Stage 1 using ONLY demographic labels (gender/language) pooled
    over both parent- and child-role embeddings in the train split -- no
    kinship pair supervision here, by design (see Section methodology and
    the paper Row 3 rationale).

    Fixes over the first version: (1) an anti-collapse term so e_res isn't
    just squeezed toward zero by the adversary -- either whole-embedding
    reconstruction (losses.reconstruction_loss, the original fix) or, since
    the sweep (README.md "What's still open") suggests reconstruction may
    force e_res to retain irrelevant nuisance variation, a lighter VICReg-style
    per-dimension variance floor (losses.variance_preservation_loss) that
    prevents collapse without requiring e_res to reconstruct everything --
    and (2) a DANN-style grl_lambda warm-up (0 -> target over training) so the
    adversarial pressure doesn't dominate before the other heads have learned
    anything.
    """
    model = DisentangleBottleneck(EMB_DIM, res_dim=EMB_DIM, demo_dim=EMB_DIM,
                                   num_genders=num_genders, num_languages=num_langs,
                                   grl_lambda=0.0)
    # weight_decay matters specifically for anti_collapse="variance": with no
    # invariance/similarity term to bound representation scale (unlike full
    # VICReg's paired-view setup), a bare variance floor is trivially satisfied
    # by growing res_head's output weight norm for free (diagnosed in
    # README.md) -- weight decay directly counters that degenerate solution.
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    rng = random.Random(seed)

    x = torch.cat([train_t["parent_emb"], train_t["child_emb"]], dim=0)
    gender = torch.cat([train_t["parent_gender"], train_t["child_gender"]], dim=0)
    lang = torch.cat([train_t["parent_lang"], train_t["child_lang"]], dim=0)
    target_norm_sq = x.pow(2).sum(dim=-1).mean().item()  # match e_res's scale to x's real, bounded magnitude

    n = x.shape[0]
    for epoch in range(epochs):
        progress = epoch / max(1, epochs - 1)
        model.grl_lambda = grl_lambda * (2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0)

        total_loss, total_demo, total_adv, total_aux, total_scale = 0.0, 0.0, 0.0, 0.0, 0.0
        for idx in batches(n, 128, rng):
            idx_t = torch.tensor(idx)
            out = model(x[idx_t])
            demo_loss, adv_loss = demographic_losses(out, gender[idx_t], lang[idx_t])
            scale_loss = torch.tensor(0.0)
            if anti_collapse == "reconstruction":
                aux_loss = reconstruction_loss(out, x[idx_t])
            elif anti_collapse == "variance":
                # variance floor alone is trivially gameable by unbounded scale growth
                # (diagnosed in README.md) -- pair it with an explicit scale penalty.
                aux_loss = variance_preservation_loss(out["e_res"])
                scale_loss = scale_penalty_loss(out["e_res"], target_norm_sq)
            else:
                raise ValueError(anti_collapse)
            loss = demo_loss + adv_loss + recon_weight * aux_loss + 1e-3 * scale_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            total_loss += loss.item()
            total_demo += demo_loss.item()
            total_adv += adv_loss.item()
            total_aux += aux_loss.item()
            total_scale += scale_loss.item()
        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"    [disentangle:{anti_collapse}] epoch {epoch+1}/{epochs} grl_lambda={model.grl_lambda:.3f} "
                  f"loss={total_loss:.4f} (demo={total_demo:.4f} adv={total_adv:.4f} aux={total_aux:.4f} "
                  f"scale={total_scale:.4f})")
            if probe_fn is not None:
                probe_fn(model)
    return model


def train_hyperbolic(train_t, residual_fn, epochs, lr, seed, K=0.1, c=1.0):
    """Trains Stage 2 (hyperbolic projector) on the parent-child kin/non-kin
    pairs, using entailment-cone energy for the directional score."""
    model = HyperbolicProjector(EMB_DIM, hyp_dim=EMB_DIM, c=c)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(seed)

    n = train_t["parent_emb"].shape[0]
    for epoch in range(epochs):
        total_loss = 0.0
        for idx in batches(n, 128, rng):
            idx_t = torch.tensor(idx)
            with torch.no_grad():
                p_res = residual_fn(train_t["parent_emb"][idx_t])
                c_res = residual_fn(train_t["child_emb"][idx_t])
                n_res = residual_fn(train_t["neg_child_emb"][idx_t])
            p_hyp = model(p_res)
            c_hyp = model(c_res)
            n_hyp = model(n_res)
            loss = entailment_cone_loss(p_hyp, c_hyp, n_hyp, K=K, c=c)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"    [hyperbolic] epoch {epoch+1}/{epochs} loss={total_loss:.4f}")
    return model


def train_euclidean_affine(train_t, epochs, lr, seed):
    model = EuclideanAsymmetricAffine(EMB_DIM)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(seed)
    n = train_t["parent_emb"].shape[0]
    for epoch in range(epochs):
        total_loss = 0.0
        for idx in batches(n, 128, rng):
            idx_t = torch.tensor(idx)
            parent_proj = model.affine(train_t["parent_emb"][idx_t])
            pos_sim = F.cosine_similarity(parent_proj, train_t["child_emb"][idx_t], dim=-1)
            neg_sim = F.cosine_similarity(parent_proj, train_t["neg_child_emb"][idx_t], dim=-1)
            loss = F.relu(0.3 - pos_sim + neg_sim).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"    [euclidean_affine] epoch {epoch+1}/{epochs} loss={total_loss:.4f}")
    return model


def score_pc(config, pc_t, disentangler=None, hyp_model=None, affine_model=None):
    with torch.no_grad():
        if config == "zero_shot_cosine":
            pos = F.cosine_similarity(pc_t["parent_emb"], pc_t["child_emb"], dim=-1)
            neg = F.cosine_similarity(pc_t["parent_emb"], pc_t["neg_child_emb"], dim=-1)
        elif config == "euclidean_affine":
            parent_proj = affine_model.affine(pc_t["parent_emb"])
            pos = F.cosine_similarity(parent_proj, pc_t["child_emb"], dim=-1)
            neg = F.cosine_similarity(parent_proj, pc_t["neg_child_emb"], dim=-1)
        elif config == "disentangle_only":
            p_res = disentangler(pc_t["parent_emb"])["e_res"]
            c_res = disentangler(pc_t["child_emb"])["e_res"]
            n_res = disentangler(pc_t["neg_child_emb"])["e_res"]
            pos = F.cosine_similarity(p_res, c_res, dim=-1)
            neg = F.cosine_similarity(p_res, n_res, dim=-1)
        elif config == "hyperbolic_only":
            from hyperbolic import entailment_energy
            p_hyp = hyp_model(pc_t["parent_emb"])
            c_hyp = hyp_model(pc_t["child_emb"])
            n_hyp = hyp_model(pc_t["neg_child_emb"])
            pos = -entailment_energy(p_hyp, c_hyp)
            neg = -entailment_energy(p_hyp, n_hyp)
        elif config == "full":
            from hyperbolic import entailment_energy
            p_res = disentangler(pc_t["parent_emb"])["e_res"]
            c_res = disentangler(pc_t["child_emb"])["e_res"]
            n_res = disentangler(pc_t["neg_child_emb"])["e_res"]
            p_hyp = hyp_model(p_res)
            c_hyp = hyp_model(c_res)
            n_hyp = hyp_model(n_res)
            pos = -entailment_energy(p_hyp, c_hyp)
            neg = -entailment_energy(p_hyp, n_hyp)
        else:
            raise ValueError(config)
    scores = torch.cat([pos, neg]).numpy()
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    return scores, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True,
                         choices=["zero_shot_cosine", "euclidean_affine", "disentangle_only",
                                  "hyperbolic_only", "full"])
    parser.add_argument("--frontend", default="ecapa", choices=["ecapa", "wavlm", "redimnet"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--disentangle-epochs", type=int, default=40,
                         help="Stage 1 usually needs more epochs than Stage 2 to converge")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grl-lambda", type=float, default=1.0)
    parser.add_argument("--recon-weight", type=float, default=1.0)
    parser.add_argument("--anti-collapse", default="reconstruction", choices=["reconstruction", "variance"])
    parser.add_argument("--weight-decay", type=float, default=0.0,
                         help="Adam weight decay for Stage 1; matters most with --anti-collapse variance")
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-demographics", action="store_true",
                         help="Primary protocol redesign: negatives must also match the "
                              "positive's parent country/language (pairs_dataset.py's "
                              "match_demographics), not just pair_type/child_gender, so a "
                              "metadata-only shortcut cannot separate positive from negative "
                              "trials (see the paper sec:experiments-shortcut). Positives "
                              "with no eligible matched negative are excluded and reported.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Loading '{args.frontend}' embeddings and metadata...")
    embeddings = load_embeddings(args.frontend)
    global EMB_DIM
    EMB_DIM = next(iter(embeddings.values())).shape[0]
    print(f"Embedding dimension: {EMB_DIM}")
    rows = load_rows()
    gender_enc, lang_enc = build_label_encoders(rows)
    country_enc = build_country_encoder(rows)
    print(f"Genders: {gender_enc.itos}, Languages: {len(lang_enc)} distinct, "
          f"Countries: {len(country_enc)} distinct")

    # val/test always use seed=0 regardless of --seed: the trial construction
    # (which negatives each positive is matched against) must stay identical
    # across a training-seed sweep, or evaluation-side sampling noise would
    # contaminate the training-variance estimate the sweep is meant to
    # isolate. Only the training split's own negative sampling and the
    # model's stochastic init/training should vary with --seed.
    train_set = PairSet(rows, embeddings, gender_enc, lang_enc, "train", seed=args.seed)
    val_set = PairSet(rows, embeddings, gender_enc, lang_enc, "val", seed=0)
    test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=0)

    train_pc = train_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    val_pc = val_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    test_pc = test_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    print(f"Parent-child pairs -- train: {len(train_pc)}, val: {len(val_pc)}, test: {len(test_pc)}")
    match_stats = {}
    if args.match_demographics:
        for name, pset in (("train", train_set), ("val", val_set), ("test", test_set)):
            excluded, total = pset.last_match_excluded, pset.last_match_total
            match_stats[name] = {"excluded": excluded, "total": total, "excluded_frac": excluded / total}
            print(f"  [{name}] demographics-matched protocol: {excluded}/{total} "
                  f"({excluded/total:.1%}) positives excluded (no eligible matched negative)")

    if not train_pc or not val_pc or not test_pc:
        print("Not enough embedded parent-child pairs yet (extraction likely still running). Aborting.")
        return

    train_t = build_pc_tensors(train_pc, country_enc=country_enc)
    val_t = build_pc_tensors(val_pc, country_enc=country_enc)
    test_t = build_pc_tensors(test_pc, country_enc=country_enc)

    disentangler, hyp_model, affine_model = None, None, None

    if args.config == "euclidean_affine":
        print("Training Euclidean asymmetric affine baseline...")
        affine_model = train_euclidean_affine(train_t, args.epochs, args.lr, args.seed)

    if args.config in ("disentangle_only", "full"):
        def probe_fn(model):
            model.eval()
            with torch.no_grad():
                e_res_val = torch.cat([
                    model(val_t["parent_emb"])["e_res"], model(val_t["child_emb"])["e_res"],
                ]).numpy()
            gender_val = torch.cat([val_t["parent_gender"], val_t["child_gender"]]).numpy()
            acc = demographic_probe_accuracy(e_res_val, gender_val, seed=args.seed)
            print(f"      -> gender-probe accuracy on residual (val, mid-training): {acc:.4f}")
            model.train()

        print("Training Stage 1 (disentanglement)...")
        disentangler = train_disentangler(train_t, len(gender_enc), len(lang_enc),
                                           args.disentangle_epochs, args.lr, args.grl_lambda, args.seed,
                                           recon_weight=args.recon_weight, probe_fn=probe_fn,
                                           anti_collapse=args.anti_collapse, weight_decay=args.weight_decay)
        disentangler.eval()

    if args.config in ("hyperbolic_only", "full"):
        if disentangler is not None:
            def residual_fn(x):
                return disentangler(x)["e_res"]
        else:
            def residual_fn(x):
                return x  # Row 4: no disentanglement, hyperbolic on raw embeddings
        print("Training Stage 2 (hyperbolic projector)...")
        hyp_model = train_hyperbolic(train_t, residual_fn, args.epochs, args.lr, args.seed)
        hyp_model.eval()

    # anti_collapse only matters (and is only user-controlled) for configs with
    # a disentanglement stage; folding it into the trial-file tag stops
    # reconstruction/variance runs on the same config+frontend from
    # overwriting each other's per-trial CSVs.
    trial_tag = (f"{args.config}_{args.anti_collapse}"
                 if args.config in ("full", "disentangle_only") else args.config)
    if args.config in ("full", "disentangle_only") and args.grl_lambda == 0:
        trial_tag += "_lambda0"  # removal-off ablation, kept apart from the Table IV runs
    if args.match_demographics:
        trial_tag += "_matched"

    results = {"config": args.config, "frontend": args.frontend}
    pc_by_split = {"val": val_pc, "test": test_pc}
    for split_name, t in (("val", val_t), ("test", test_t)):
        scores, labels = score_pc(args.config, t, disentangler, hyp_model, affine_model)
        pair_types = [p["pair_type"] for p in pc_by_split[split_name]] * 2
        positive_ids = [p["positive_id"] for p in pc_by_split[split_name]] * 2
        if args.match_demographics:
            # Unique-positive-weighted EER (peer-review-flagged bug, fixed
            # 2026-08-16): under up-to-neg_ratio negatives per positive, the
            # naive compute_eer(scores, labels) above double/triple-counts a
            # positive's score once per sampled negative, weighting FRR by
            # demographic candidate-pool size rather than by number of
            # genuine pairs. See evaluate.py's compute_eer_weighted docstring.
            pos_scores, neg_scores = dedupe_positive_scores(scores, labels, positive_ids)
            eer = compute_eer(scores, labels)  # kept for continuity/comparison, not the headline number
            eer_weighted = compute_eer_weighted(pos_scores, neg_scores)
            results[f"{split_name}_pc_eer_naive_duplicated"] = eer
            results[f"{split_name}_pc_eer"] = eer_weighted
            results[f"{split_name}_pc_n_unique_positives"] = len(pos_scores)
            results[f"{split_name}_pc_n_negatives"] = len(neg_scores)
            print(f"{split_name} parent-child strict-KV EER (unique-positive-weighted): "
                  f"{eer_weighted:.4f} (naive duplicated-positive EER was {eer:.4f}, "
                  f"{len(pos_scores)} unique positives, {len(neg_scores)} negatives)")
        else:
            eer = compute_eer(scores, labels)
            results[f"{split_name}_pc_eer"] = eer
            print(f"{split_name} parent-child strict-KV EER: {eer:.4f}")
        save_trials(
            os.path.join(RESULTS_DIR, "trials", f"{trial_tag}_{args.frontend}_{split_name}_pc.csv"),
            scores, labels, pair_types=pair_types, extra={"positive_id": positive_ids},
        )

    # Sibling pairs: unordered, evaluated separately (Section methodology-stage2),
    # by reusing whatever model was trained on parent-child pairs above (a
    # transfer test -- 36 total sibling pairs is too few to train on directly).
    if args.config in ("zero_shot_cosine", "euclidean_affine", "disentangle_only",
                        "hyperbolic_only", "full"):
        val_sib = val_set.sibling_pairs(neg_ratio=args.neg_ratio)
        test_sib = test_set.sibling_pairs(neg_ratio=args.neg_ratio)
        if val_sib and test_sib:
            for split_name, sib_pairs in (("val", val_sib), ("test", test_sib)):
                sib_t = build_sib_tensors(sib_pairs)
                scores, labels = score_siblings(args.config, sib_t, disentangler, hyp_model)
                eer = compute_eer(scores, labels)
                results[f"{split_name}_sibling_eer"] = eer
                results[f"{split_name}_sibling_n"] = len(sib_pairs)
                print(f"{split_name} sibling EER ({len(sib_pairs)} pairs, symmetric scoring): {eer:.4f}")
                sib_pair_types = [p["pair_type"] for p in sib_pairs] * 2
                save_trials(
                    os.path.join(RESULTS_DIR, "trials", f"{trial_tag}_{args.frontend}_{split_name}_sibling.csv"),
                    scores, labels, pair_types=sib_pair_types,
                )
        else:
            print("Not enough embedded sibling pairs to evaluate (val or test group has <2 examples).")

    if disentangler is not None:
        with torch.no_grad():
            e_res_test = torch.cat([
                disentangler(test_t["parent_emb"])["e_res"],
                disentangler(test_t["child_emb"])["e_res"],
            ]).numpy()
        gender_labels_test = torch.cat([test_t["parent_gender"], test_t["child_gender"]]).numpy()
        probe_acc = demographic_probe_accuracy(e_res_test, gender_labels_test, seed=args.seed)
        results["residual_gender_probe_acc"] = probe_acc
        print(f"Gender-probe accuracy on residual (test): {probe_acc:.4f} "
              f"(lower = less demographic leakage)")

        # Language IS one of Stage 1's two adversarial targets (unlike
        # country, below) -- this probe checks how much of that specific
        # targeted attribute survives, directly comparable to the gender
        # probe above rather than a new kind of check.
        lang_labels_test = torch.cat([test_t["parent_lang"], test_t["child_lang"]]).numpy()
        lang_probe_acc = demographic_probe_accuracy(e_res_test, lang_labels_test, seed=args.seed)
        results["residual_language_probe_acc"] = lang_probe_acc
        print(f"Language-probe accuracy on residual (test): {lang_probe_acc:.4f} "
              f"(lower = less demographic leakage; {len(lang_enc)}-way classification, "
              f"chance {1.0/len(lang_enc):.4f})")

        # Country is NOT an adversarial target of Stage 1 at all -- this
        # measures purely incidental leakage: does removing gender+language
        # signal also happen to reduce country-predictability, since country
        # correlates with both in this corpus (Section dataset-stats)?
        country_labels_test = torch.cat([test_t["parent_country"], test_t["child_country"]]).numpy()
        country_probe_acc = demographic_probe_accuracy(e_res_test, country_labels_test, seed=args.seed)
        results["residual_country_probe_acc"] = country_probe_acc
        print(f"Country-probe accuracy on residual (test): {country_probe_acc:.4f} "
              f"(lower = less demographic leakage; {len(country_enc)}-way classification, "
              f"chance {1.0/len(country_enc):.4f}; country is NOT a Stage-1 adversarial "
              f"target, so this measures incidental rather than targeted leakage)")

    try:  # round-2 patch 2026-11-28: probes on unique clips, canonical labels
        from probe_fixed import fixed_probes
        results["probe_fixed_raw"] = fixed_probes(test_pc, embeddings, rows, None, seed=args.seed)
        if disentangler is not None:
            results["probe_fixed_residual"] = fixed_probes(
                test_pc, embeddings, rows, lambda x: disentangler(x)["e_res"], seed=args.seed)
        print("probe_fixed:", {k: {a: round(v["acc"], 3) for a, v in d.items()}
                               for k, d in results.items() if k.startswith("probe_fixed")})
    except Exception as exc:
        print("probe_fixed failed:", exc)
    if match_stats:
        results["match_demographics_stats"] = match_stats
    out_suffix = "_matched" if args.match_demographics else ""
    # Non-default seeds get their own filename (seed=0 keeps the original
    # name for backward compatibility with every already-reported result)
    # so a training-seed sweep doesn't overwrite the same file on every run.
    seed_suffix = f"_seed{args.seed}" if args.seed != 0 else ""
    # Use trial_tag's base (config+anti_collapse, e.g. "full_variance") rather
    # than args.config alone -- otherwise reconstruction and variance runs for
    # the same config+frontend silently overwrite the same results JSON (the
    # trial CSVs were already correctly disambiguated by trial_tag; the
    # results JSON was not, a real bug that lost reconstruction's own
    # leakage/EER numbers whenever variance ran afterward for the same
    # frontend).
    results_tag = trial_tag[:-len("_matched")] if trial_tag.endswith("_matched") else trial_tag
    out_path = os.path.join(RESULTS_DIR, f"{results_tag}_{args.frontend}{out_suffix}{seed_suffix}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote results to {out_path}")


if __name__ == "__main__":
    main()
