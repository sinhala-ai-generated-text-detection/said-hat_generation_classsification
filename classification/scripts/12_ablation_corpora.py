"""
Artefact ablation, step 1: build three corpus versions from the dataset, applying the SAME transformation to both classes.

  raw                        — the original text_id/text, split intact
  normalized                 — <LAT> placeholder + emoji-strip + wiki-markup
                                strip + whitespace/quote/dash normalization
  normalized_length_matched  — normalized, then each human/AI pair truncated
                                to the shorter member's word count

Saved to results/<version>/corpora/{raw,normalized,normalized_length_matched}.parquet.
Verifies pairing (group), split assignment, and label balance survive all
three versions.

On dataset v3.0, "raw" means the published v3.0 text, which is already cleaned.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd

from data_utils import CORPORA_DIR, load_dataset_df, verify_pairing_and_splits
from normalize import normalize_text, NormalizeConfig, length_match_pair, check_word_count_preserved, latin_to_placeholder

RESULTS_DIR = CORPORA_DIR
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_raw(df: pd.DataFrame) -> pd.DataFrame:
    return df.copy()


def build_normalized(df: pd.DataFrame) -> pd.DataFrame:
    cfg = NormalizeConfig()
    out = df.copy()
    out["text"] = out["text"].map(lambda t: normalize_text(t, cfg))
    out["word_count"] = out["text"].str.split().map(len)
    return out


def build_length_matched(normalized_df: pd.DataFrame) -> pd.DataFrame:
    out = normalized_df.copy()
    new_text = out["text"].copy()
    for grp, idx in out.groupby("group").groups.items():
        assert len(idx) == 2, f"group {grp} does not have exactly 2 rows"
        i0, i1 = idx
        t0, t1 = out.loc[i0, "text"], out.loc[i1, "text"]
        n0, n1 = length_match_pair(t0, t1)
        new_text.loc[i0] = n0
        new_text.loc[i1] = n1
    out["text"] = new_text
    out["word_count"] = out["text"].str.split().map(len)
    return out


def verify_word_count_preservation(raw_df: pd.DataFrame, n_check: int = 300) -> None:
    """Spot-check that the <LAT> substitution step alone preserves word
    count (whitespace/punct collapsing is allowed to shrink runs of
    whitespace, which does not change word count either, since split()
    already collapses whitespace runs)."""
    sample = raw_df.sample(min(n_check, len(raw_df)), random_state=0)
    bad = 0
    for t in sample.text:
        only_lat = latin_to_placeholder(t)
        if not check_word_count_preserved(t, only_lat):
            bad += 1
    assert bad == 0, f"{bad}/{len(sample)} docs changed word count after <LAT> substitution alone"
    print(f"  word-count preservation check ok: {len(sample)}/{len(sample)} docs")


def main():
    df = load_dataset_df()
    verify_pairing_and_splits(df)
    print(f"loaded {len(df)} docs, integrity ok")

    print("\n[1/3] raw")
    raw = build_raw(df)
    verify_pairing_and_splits(raw)
    raw.to_parquet(os.path.join(RESULTS_DIR, "raw.parquet"))
    print(f"  saved raw.parquet ({len(raw)} rows)")

    print("\n[2/3] normalized")
    verify_word_count_preservation(df)
    normalized = build_normalized(df)
    verify_pairing_and_splits(normalized)
    normalized.to_parquet(os.path.join(RESULTS_DIR, "normalized.parquet"))
    print(f"  saved normalized.parquet ({len(normalized)} rows)")
    print(f"  mean word_count raw={raw.word_count.mean():.1f} normalized={normalized.word_count.mean():.1f}")

    print("\n[3/3] normalized_length_matched")
    matched = build_length_matched(normalized)
    verify_pairing_and_splits(matched)
    # pair-level check: within every group, both rows now have equal word count
    bad_pairs = 0
    for grp, sub in matched.groupby("group"):
        wc = sub.word_count.values
        if wc[0] != wc[1]:
            bad_pairs += 1
    assert bad_pairs == 0, f"{bad_pairs} pairs are not length-matched"
    print(f"  length-matched pair check ok: 0/{matched.group.nunique()} pairs mismatched")
    matched.to_parquet(os.path.join(RESULTS_DIR, "normalized_length_matched.parquet"))
    print(f"  saved normalized_length_matched.parquet ({len(matched)} rows)")
    print(f"  mean word_count = {matched.word_count.mean():.1f} "
          f"(min possible per pair, so <= normalized mean)")

    print("\n" + "=" * 70)
    print("CORPORA DONE — all three corpus versions saved and verified.")
    for name in ["raw", "normalized", "normalized_length_matched"]:
        p = os.path.join(RESULTS_DIR, f"{name}.parquet")
        print(f"  {name:28s} {os.path.getsize(p)/1e6:6.2f} MB")


if __name__ == "__main__":
    main()
