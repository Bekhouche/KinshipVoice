"""
Reproduction of the TripletNet of Sun et al. (2024) from their released notebook,
on frozen embeddings and the family-disjoint splits (one deviation: no training
on the test loader).

Usage:
    python src/sota_tripletnet.py [--frontend] [--epochs] [--lr] [--seed] [--neg-ratio] [--match-demographics]
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import train as T
from evaluate import compute_eer, compute_eer_weighted, dedupe_positive_scores, save_trials
from pairs_dataset import PairSet, build_label_encoders, load_rows

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


class TripletNetSOTA(nn.Module):
    """Verbatim port of the "old model" TripletNet in their notebook (cell 6)."""

    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256, bias=False)
        self.bn1 = nn.BatchNorm1d(256)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, 128, bias=False)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class TripletLossSOTA(nn.Module):
    """Verbatim port of their TripletLoss (cell 6): margin triplet loss + L2
    regularization on the embedding norms."""

    def __init__(self, margin=1, lambda_reg=1e-3):
        super().__init__()
        self.margin = margin
        self.lambda_reg = lambda_reg

    def forward(self, anchor, positive, negative):
        pos_dist = torch.nn.functional.pairwise_distance(anchor, positive)
        neg_dist = torch.nn.functional.pairwise_distance(anchor, negative)
        triplet_loss = torch.relu(pos_dist - neg_dist + self.margin).mean()
        reg_term = (anchor.norm(2) + positive.norm(2) + negative.norm(2)).mean()
        return triplet_loss + self.lambda_reg * reg_term


def train_epoch_sota(model, criterion, optimizer, anchor, positive, negative, batch_size=32):
    model.train()
    n = anchor.shape[0]
    idx = torch.randperm(n)
    total_loss = 0.0
    n_batches = 0
    for i in range(0, n, batch_size):
        b = idx[i:i + batch_size]
        optimizer.zero_grad()
        a_out = model(anchor[b])
        p_out = model(positive[b])
        n_out = model(negative[b])
        loss = criterion(a_out, p_out, n_out)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(1, n_batches)


def standardize(train_x, *others):
    """Their notebook uses sklearn StandardScaler fit on train, applied to val/test."""
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True) + 1e-8
    out = [(train_x - mean) / std]
    for x in others:
        out.append((x - mean) / std)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontend", required=True, choices=["ecapa", "wavlm", "redimnet"])
    parser.add_argument("--epochs", type=int, default=5, help="Their notebook uses 5")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--neg-ratio", type=int, default=1)
    parser.add_argument("--match-demographics", action="store_true",
                         help="Primary protocol: negatives must also match the positive's "
                              "parent country/language (see train.py's identical flag).")
    args = parser.parse_args()

    T.set_seed(args.seed)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Loading '{args.frontend}' embeddings and metadata...")
    embeddings = T.load_embeddings(args.frontend)
    dim = next(iter(embeddings.values())).shape[0]
    print(f"Embedding dimension: {dim}")

    rows = load_rows()
    gender_enc, lang_enc = build_label_encoders(rows)

    train_set = PairSet(rows, embeddings, gender_enc, lang_enc, "train", seed=args.seed)
    val_set = PairSet(rows, embeddings, gender_enc, lang_enc, "val", seed=args.seed)
    test_set = PairSet(rows, embeddings, gender_enc, lang_enc, "test", seed=args.seed)

    train_pc = train_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    val_pc = val_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    test_pc = test_set.parent_child_pairs(neg_ratio=args.neg_ratio, match_demographics=args.match_demographics)
    print(f"Parent-child pairs -- train: {len(train_pc)}, val: {len(val_pc)}, test: {len(test_pc)}")

    train_t = T.build_pc_tensors(train_pc)
    val_t = T.build_pc_tensors(val_pc)
    test_t = T.build_pc_tensors(test_pc)

    # Their notebook standardizes features with a scaler fit on train (cell 1/3/5).
    train_anchor, val_anchor, test_anchor = standardize(
        train_t["parent_emb"], val_t["parent_emb"], test_t["parent_emb"])
    train_pos, val_pos, test_pos = standardize(
        train_t["child_emb"], val_t["child_emb"], test_t["child_emb"])
    train_neg, val_neg, test_neg = standardize(
        train_t["neg_child_emb"], val_t["neg_child_emb"], test_t["neg_child_emb"])

    model = TripletNetSOTA(input_dim=dim)
    criterion = TripletLossSOTA()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    for epoch in range(args.epochs):
        train_loss = train_epoch_sota(model, criterion, optimizer, train_anchor, train_pos, train_neg)
        print(f"epoch {epoch+1}/{args.epochs} train_loss={train_loss:.4f}")

    def score(anchor, pos, neg):
        model.eval()
        with torch.no_grad():
            a_out, p_out, n_out = model(anchor), model(pos), model(neg)
            pos_score = -torch.nn.functional.pairwise_distance(a_out, p_out)
            neg_score = -torch.nn.functional.pairwise_distance(a_out, n_out)
        scores = torch.cat([pos_score, neg_score]).numpy()
        labels = np.concatenate([np.ones(len(pos_score)), np.zeros(len(neg_score))])
        return scores, labels

    tag = "sota_tripletnet_matched" if args.match_demographics else "sota_tripletnet"
    results = {"config": "sota_tripletnet", "frontend": args.frontend}
    if args.match_demographics:
        results["match_demographics_stats"] = {
            "val": {"excluded": val_set.last_match_excluded, "total": val_set.last_match_total},
            "test": {"excluded": test_set.last_match_excluded, "total": test_set.last_match_total},
        }
    pc_by_split = {"val": val_pc, "test": test_pc}
    for split_name, (a, p, n) in (("val", (val_anchor, val_pos, val_neg)),
                                   ("test", (test_anchor, test_pos, test_neg))):
        scores, labels = score(a, p, n)
        pair_types = [pr["pair_type"] for pr in pc_by_split[split_name]] * 2
        positive_ids = [pr["positive_id"] for pr in pc_by_split[split_name]] * 2
        if args.match_demographics:
            pos_scores, neg_scores = dedupe_positive_scores(scores, labels, positive_ids)
            eer = compute_eer_weighted(pos_scores, neg_scores)
            results[f"{split_name}_pc_eer_naive_duplicated"] = compute_eer(scores, labels)
            results[f"{split_name}_pc_n_unique_positives"] = len(pos_scores)
            results[f"{split_name}_pc_n_negatives"] = len(neg_scores)
        else:
            eer = compute_eer(scores, labels)
        results[f"{split_name}_pc_eer"] = eer
        print(f"{split_name} parent-child strict-KV EER (SOTA TripletNet): {eer:.4f}")
        save_trials(
            os.path.join(RESULTS_DIR, "trials", f"{tag}_{args.frontend}_{split_name}_pc.csv"),
            scores, labels, pair_types=pair_types, extra={"positive_id": positive_ids},
        )

    out_path = os.path.join(RESULTS_DIR, f"{tag}_{args.frontend}.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote results to {out_path}")


if __name__ == "__main__":
    main()
