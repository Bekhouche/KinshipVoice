"""
Positive and negative trials of KinshipVoice.

Reads data/kinship_voice_pairs.csv (written by prepare_data.py) and builds, for one
split, the parent-child and sibling trials:

  - positives are the labeled pairs of the split (the split is family-disjoint);
  - a legacy negative pairs the parent with the child of another family of the
    same split, relation type and child gender;
  - a matched negative (primary protocol, match_demographics=True) must in
    addition share the parent's ISO country and at least one ISO language, and
    the positive itself must be self-matched; positives with no eligible
    negative are excluded and counted.

Negatives are chosen deterministically. For the official splits (train, val,
test) and seeds 0-4, the negatives are read from protocol/negatives.csv.gz,
which lists exactly the negatives used in the paper. For any other split (for
example the resampled splits of repeated_split_eval.py) a candidate is ranked
by a SHA-256 hash of the seed and the two pair codes, which does not depend on
the size or order of the candidate pool.
"""
import csv
import gzip
import hashlib
import os

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_CSV = os.path.join(ROOT, "data", "kinship_voice_pairs.csv")
PROTOCOL_NEGATIVES = os.path.join(ROOT, "protocol", "negatives.csv.gz")

PARENT_CHILD_TYPES = {"Father-Son", "Father-Daughter", "Mother-Son", "Mother-Daughter"}
SIBLING_TYPES = {"Brother-Brother", "Sister-Sister", "Brother-Sister"}

_OFFICIAL = None


def official_negatives():
    """{(seed, split, kind, pair_id): {k: neg_pair_id}} from protocol/negatives.csv.gz."""
    global _OFFICIAL
    if _OFFICIAL is None:
        _OFFICIAL = {}
        if os.path.exists(PROTOCOL_NEGATIVES):
            with gzip.open(PROTOCOL_NEGATIVES, "rt", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    key = (int(r["seed"]), r["split"], r["kind"], r["pair_id"])
                    _OFFICIAL.setdefault(key, {})[int(r["k"])] = r["neg_pair_id"]
    return _OFFICIAL


def load_rows():
    if not os.path.exists(SPLITS_CSV):
        raise SystemExit(f"{SPLITS_CSV} not found: run src/prepare_data.py first")
    with open(SPLITS_CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def norm(s):
    return (s or "").strip().lower() or "unknown"


_GENDER_MAP = {"m": "m", "male": "m", "f": "f", "female": "f"}


def norm_gender(s):
    return _GENDER_MAP.get(norm(s), "unknown")


def _iso_country(row, role):
    """ISO 3166-1 country code of role ("parent" or "child"); "" if unresolved."""
    return (row.get(f"{role}_country_iso") or "").strip()


def _iso_langs(row, role):
    """Set of ISO 639 language codes of role (a speaker may have several)."""
    raw = (row.get(f"{role}_language_iso") or "").strip()
    return {c.strip() for c in raw.split(",") if c.strip()}


def iso_demographics_match(row_a, role_a, row_b, role_b):
    """Same ISO country and at least one shared ISO language. Missing data never matches."""
    ca, cb = _iso_country(row_a, role_a), _iso_country(row_b, role_b)
    if not ca or not cb or ca != cb:
        return False
    la, lb = _iso_langs(row_a, role_a), _iso_langs(row_b, role_b)
    return bool(la and lb and (la & lb))


class LabelEncoder:
    def __init__(self, values):
        uniq = sorted(set(values))
        self.stoi = {v: i for i, v in enumerate(uniq)}
        self.itos = uniq

    def __len__(self):
        return len(self.itos)

    def encode(self, v):
        return self.stoi.get(v, 0)


def build_label_encoders(rows):
    """Gender and language encoders (language = the annotators' raw strings, as in the paper)."""
    genders = [norm_gender(r["parent_gender"]) for r in rows] + [norm_gender(r["child_gender"]) for r in rows]
    langs = [norm(r["parent_language"]) for r in rows] + [norm(r["child_language"]) for r in rows]
    return LabelEncoder(genders), LabelEncoder(langs)


def build_country_encoder(rows):
    countries = [norm(r["parent_country"]) for r in rows] + [norm(r["child_country"]) for r in rows]
    return LabelEncoder(countries)


class PairSet:
    """Positive rows of one split, grouped for negative sampling, with an embeddings lookup."""

    def __init__(self, rows, embeddings, gender_enc, lang_enc, split, seed=0):
        self.embeddings = embeddings
        self.gender_enc = gender_enc
        self.lang_enc = lang_enc
        self.seed = seed
        self.split = split

        self.rows = [
            r for r in rows
            if r["split"] == split
            and r["parent_audio_path"] in embeddings
            and r["child_audio_path"] in embeddings
        ]
        self.pc_rows = [r for r in self.rows if r["pair_type"] in PARENT_CHILD_TYPES]
        self.sib_rows = [r for r in self.rows if r["pair_type"] in SIBLING_TYPES]

        # parent-child negatives stay within the same relation type and child gender
        self._pc_by_group = {}
        for r in self.pc_rows:
            key = (r["pair_type"], norm_gender(r["child_gender"]))
            self._pc_by_group.setdefault(key, []).append(r)
        self._sib_by_group = {}
        for r in self.sib_rows:
            self._sib_by_group.setdefault(r["pair_type"], []).append(r)

    def _emb(self, path):
        return self.embeddings[path]

    def _official(self, kind, row):
        return official_negatives().get((self.seed, self.split, kind, row["pair_id"]))

    def _stable_score(self, row, candidate, *extra):
        key = "|".join([str(self.seed), row["pair_id"], candidate["pair_id"], *map(str, extra)])
        return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16)

    def _pick(self, kind, row, candidates, draw_index, *extra):
        if not candidates:
            return None
        official = self._official(kind, row)
        if official is not None and draw_index in official:
            by_id = {c["pair_id"]: c for c in candidates}
            if official[draw_index] in by_id:
                return by_id[official[draw_index]]
        return min(candidates, key=lambda c: self._stable_score(row, c, *extra, draw_index))

    def _sample_negative_child(self, positive_row, group_key, draw_index=0):
        candidates = [c for c in self._pc_by_group[group_key] if c["family_id"] != positive_row["family_id"]]
        return self._pick("legacy", positive_row, candidates, draw_index)

    def _sample_matched_negative_children(self, positive_row, group_key, neg_ratio):
        """Up to neg_ratio different-family negatives whose child matches the positive's
        parent in ISO country and language, without replacement."""
        eligible = [
            c for c in self._pc_by_group[group_key]
            if c["family_id"] != positive_row["family_id"]
            and iso_demographics_match(positive_row, "parent", c, "child")
        ]
        official = self._official("matched", positive_row)
        if official is not None and neg_ratio <= 3:
            by_id = {c["pair_id"]: c for c in eligible}
            picks = [official[k] for k in sorted(official)][:neg_ratio]
            if all(p in by_id for p in picks) and len(picks) == min(neg_ratio, len(eligible)):
                return [by_id[p] for p in picks]
        eligible.sort(key=lambda c: self._stable_score(positive_row, c))
        return eligible[:neg_ratio]

    def parent_child_pairs(self, neg_ratio=1, match_demographics=False, exclude_same_video=False):
        """Trials as dicts with parent, child and negative-child embeddings plus metadata.

        match_demographics=True is the primary protocol of the paper. Exclusions are
        counted in last_match_excluded / last_match_total / last_self_mismatch_excluded.
        exclude_same_video=True drops positives whose two clips come from one video
        (the different-video control)."""
        out = []
        n_excluded = n_total = n_self_mismatch = n_same_video_excluded = 0
        for r in self.pc_rows:
            if exclude_same_video and str(r.get("same_video", "0")) == "1":
                n_same_video_excluded += 1
                continue
            group_key = (r["pair_type"], norm_gender(r["child_gender"]))
            if group_key not in self._pc_by_group or len(self._pc_by_group[group_key]) < 2:
                if match_demographics:
                    n_total += 1
                    n_excluded += 1
                continue
            parent_emb = self._emb(r["parent_audio_path"])
            child_emb = self._emb(r["child_audio_path"])
            if match_demographics:
                n_total += 1
                if not iso_demographics_match(r, "parent", r, "child"):
                    n_excluded += 1
                    n_self_mismatch += 1
                    continue
                neg_rows = self._sample_matched_negative_children(r, group_key, neg_ratio)
                if not neg_rows:
                    n_excluded += 1
                    continue
            else:
                neg_rows = [self._sample_negative_child(r, group_key, draw_index=k) for k in range(neg_ratio)]
                neg_rows = [n for n in neg_rows if n is not None]
            positive_id = r["parent_audio_path"] + "|" + r["child_audio_path"]
            for neg_row in neg_rows:
                out.append({
                    "positive_id": positive_id,
                    "parent_emb": parent_emb,
                    "child_emb": child_emb,
                    "neg_child_emb": self._emb(neg_row["child_audio_path"]),
                    "pair_type": r["pair_type"],
                    "parent_gender": self.gender_enc.encode(norm_gender(r["parent_gender"])),
                    "child_gender": self.gender_enc.encode(norm_gender(r["child_gender"])),
                    "parent_lang": self.lang_enc.encode(norm(r["parent_language"])),
                    "child_lang": self.lang_enc.encode(norm(r["child_language"])),
                    "parent_country": norm(r["parent_country"]),
                    "child_country": norm(r["child_country"]),
                    "neg_child_country": norm(neg_row["child_country"]),
                    "parent_language": norm(r["parent_language"]),
                    "child_language": norm(r["child_language"]),
                    "neg_child_language": norm(neg_row["child_language"]),
                    "family_id": r["family_id"],
                    "neg_family_id": neg_row["family_id"],
                })
        if match_demographics:
            self.last_match_excluded = n_excluded
            self.last_match_total = n_total
            self.last_self_mismatch_excluded = n_self_mismatch
        self.last_same_video_excluded = n_same_video_excluded
        return out

    def parent_child_pairs_with_meta(self, neg_ratio=1):
        """Legacy trials with raw country and language strings only (metadata-only baseline)."""
        out = []
        for r in self.pc_rows:
            group_key = (r["pair_type"], norm_gender(r["child_gender"]))
            if len(self._pc_by_group[group_key]) < 2:
                continue
            for k in range(neg_ratio):
                neg_row = self._sample_negative_child(r, group_key, draw_index=k)
                if neg_row is None:
                    continue
                out.append({
                    "pair_type": r["pair_type"],
                    "parent_language": norm(r["parent_language"]),
                    "child_language": norm(r["child_language"]),
                    "neg_child_language": norm(neg_row["child_language"]),
                    "parent_country": norm(r["parent_country"]),
                    "child_country": norm(r["child_country"]),
                    "neg_child_country": norm(neg_row["child_country"]),
                })
        return out

    def parent_child_pairs_with_iso(self, neg_ratio=1, match_demographics=False):
        """Same trials as parent_child_pairs, with ISO country codes (region analysis)."""
        out = []
        for r in self.pc_rows:
            group_key = (r["pair_type"], norm_gender(r["child_gender"]))
            if group_key not in self._pc_by_group or len(self._pc_by_group[group_key]) < 2:
                continue
            if match_demographics:
                if not iso_demographics_match(r, "parent", r, "child"):
                    continue
                neg_rows = self._sample_matched_negative_children(r, group_key, neg_ratio)
            else:
                neg_rows = [self._sample_negative_child(r, group_key, draw_index=k) for k in range(neg_ratio)]
                neg_rows = [n for n in neg_rows if n is not None]
            positive_id = r["parent_audio_path"] + "|" + r["child_audio_path"]
            for neg_row in neg_rows:
                out.append({
                    "positive_id": positive_id,
                    "parent_emb": self._emb(r["parent_audio_path"]),
                    "child_emb": self._emb(r["child_audio_path"]),
                    "neg_child_emb": self._emb(neg_row["child_audio_path"]),
                    "pair_type": r["pair_type"],
                    "parent_country_iso": r.get("parent_country_iso", ""),
                    "child_country_iso": r.get("child_country_iso", ""),
                    "neg_child_country_iso": neg_row.get("child_country_iso", ""),
                })
        return out

    def _sample_negative_sibling(self, positive_row, group_key, draw_index=0):
        candidates = [c for c in self._sib_by_group[group_key] if c["family_id"] != positive_row["family_id"]]
        return self._pick("sibling", positive_row, candidates, draw_index, "sibling")

    def sibling_pairs(self, neg_ratio=1):
        out = []
        for r in self.sib_rows:
            group_key = r["pair_type"]
            if len(self._sib_by_group[group_key]) < 2:
                continue
            a_emb = self._emb(r["parent_audio_path"])
            b_emb = self._emb(r["child_audio_path"])
            for k in range(neg_ratio):
                neg_row = self._sample_negative_sibling(r, group_key, draw_index=k)
                if neg_row is None:
                    continue
                out.append({
                    "a_emb": a_emb,
                    "b_emb": b_emb,
                    "neg_b_emb": self._emb(neg_row["child_audio_path"]),
                    "pair_type": r["pair_type"],
                })
        return out


def stack(field, items):
    return torch.stack([it[field] for it in items])
