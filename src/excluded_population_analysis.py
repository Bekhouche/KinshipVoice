"""
Composition (country, language, relation) of the positives excluded by the matched protocol.

Usage:
    python src/excluded_population_analysis.py
"""
import json
import os
from collections import Counter

from pairs_dataset import PARENT_CHILD_TYPES, iso_demographics_match, load_rows, norm_gender

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _duration(row, role):
    try:
        start = float(row[f"{role}_start"])
        end = float(row[f"{role}_end"])
        d = end - start
        return d if d > 0 else None
    except (ValueError, TypeError, KeyError):
        return None


def classify_rows(rows):
    """Returns (retained, self_mismatch, zero_eligible) row lists, pooled
    across every split -- mirrors parent_child_pairs's own two-stage
    exclusion check exactly, but per-row rather than aggregate-only."""
    pc_rows = [r for r in rows if r["pair_type"] in PARENT_CHILD_TYPES]
    by_split_group = {}
    for r in pc_rows:
        key = (r["split"], r["pair_type"], norm_gender(r["child_gender"]))
        by_split_group.setdefault(key, []).append(r)

    retained, self_mismatch, zero_eligible = [], [], []
    for r in pc_rows:
        if not iso_demographics_match(r, "parent", r, "child"):
            self_mismatch.append(r)
            continue
        key = (r["split"], r["pair_type"], norm_gender(r["child_gender"]))
        group = by_split_group.get(key, [])
        has_eligible = any(
            c["family_id"] != r["family_id"] and iso_demographics_match(r, "parent", c, "child")
            for c in group
        )
        if has_eligible:
            retained.append(r)
        else:
            zero_eligible.append(r)
    return retained, self_mismatch, zero_eligible


def _profile(rows, family_counts):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    country_counts = Counter(r.get("parent_country_iso") or "?" for r in rows)
    lang_counts = Counter()
    for r in rows:
        for code in (r.get("parent_language_iso") or "?").split(","):
            lang_counts[code.strip() or "?"] += 1
    relation_counts = Counter(r["pair_type"] for r in rows)
    gender_counts = Counter(f'{r["parent_gender"]}-{r["child_gender"]}' for r in rows)
    durations = [d for r in rows for d in [_duration(r, "child")] if d is not None]
    fam_sizes = [family_counts[r["family_id"]] for r in rows]

    def top(counter, k=8):
        total = sum(counter.values())
        return [{"key": key, "n": c, "frac": c / total} for key, c in counter.most_common(k)]

    return {
        "n": n,
        "top_countries": top(country_counts),
        "top_languages": top(lang_counts),
        "relation_types": top(relation_counts, k=len(relation_counts)),
        "gender_combinations": top(gender_counts, k=len(gender_counts)),
        "mean_child_clip_duration_s": sum(durations) / len(durations) if durations else None,
        "median_child_clip_duration_s": sorted(durations)[len(durations) // 2] if durations else None,
        "mean_family_cluster_size": sum(fam_sizes) / len(fam_sizes) if fam_sizes else None,
    }


def main():
    rows = load_rows()
    pc_rows = [r for r in rows if r["pair_type"] in PARENT_CHILD_TYPES]
    family_counts = Counter(r["family_id"] for r in rows)

    retained, self_mismatch, zero_eligible = classify_rows(rows)
    excluded = self_mismatch + zero_eligible

    out = {
        "pooled_all_splits": {
            "n_total_pc_rows": len(pc_rows),
            "n_retained": len(retained),
            "n_self_mismatch_excluded": len(self_mismatch),
            "n_zero_eligible_excluded": len(zero_eligible),
            "retained_profile": _profile(retained, family_counts),
            "self_mismatch_profile": _profile(self_mismatch, family_counts),
            "zero_eligible_profile": _profile(zero_eligible, family_counts),
            "all_excluded_profile": _profile(excluded, family_counts),
        }
    }

    for split in ("train", "val", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        r_ret, r_sm, r_ze = classify_rows(split_rows)
        out[f"split_{split}"] = {
            "n_total_pc_rows": len([r for r in split_rows if r["pair_type"] in PARENT_CHILD_TYPES]),
            "n_retained": len(r_ret),
            "n_self_mismatch_excluded": len(r_sm),
            "n_zero_eligible_excluded": len(r_ze),
        }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "excluded_population_analysis.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    p = out["pooled_all_splits"]
    print(f"Pooled (all splits): {p['n_total_pc_rows']} parent-child rows -> "
          f"{p['n_retained']} retained, {p['n_self_mismatch_excluded']} self-mismatch, "
          f"{p['n_zero_eligible_excluded']} zero-eligible")
    for name in ("retained_profile", "self_mismatch_profile", "zero_eligible_profile"):
        prof = p[name]
        print(f"\n-- {name} (n={prof['n']}) --")
        print("  top countries:", prof["top_countries"][:5])
        print("  top languages:", prof["top_languages"][:5])
        print("  relation types:", prof["relation_types"])
        print("  mean child clip duration (s):", prof["mean_child_clip_duration_s"])
        print("  mean family cluster size:", prof["mean_family_cluster_size"])
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
