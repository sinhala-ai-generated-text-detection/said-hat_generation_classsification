"""
Per-document artefact diagnostic features (scripts/11_artifact_diagnostics.py).

Every function here takes raw `text` and returns a scalar. `extract_row`
bundles them into one dict per document; `build_feature_table` runs that
over an entire dataframe.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from normalize import (
    latin_char_ratio, count_latin_tokens, count_emoji, has_wiki_markup,
    wiki_markup_token_count, punct_breakdown, punct_density, _PUNCT_MARKS,
)

# Date-like patterns: numeric day/month/year separated by / . - , also bare
# 4-digit years (Gregorian range used loosely) since AGT models were told
# "do not invent dates" in Mode A, so dates may be systematically rarer/absent.
_DATE_PATTERNS = [
    re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b"),   # 12/05/2023, 12.05.23
    re.compile(r"\b(19|20)\d{2}\b"),                       # bare 4-digit year
    re.compile(r"\b\d{1,2}(st|nd|rd|th)\b", re.I),         # 1st, 2nd (Latin ordinals)
]
_DIGIT = re.compile(r"\d")


def count_dates(text: str) -> int:
    return sum(len(p.findall(text)) for p in _DATE_PATTERNS)


def count_digits(text: str) -> int:
    return len(_DIGIT.findall(text))


def extract_row(text: str) -> dict:
    n_chars = len(text)
    n_words = len(text.split())
    pb = punct_breakdown(text)
    row = {
        "latin_char_ratio": latin_char_ratio(text),
        "latin_token_count": count_latin_tokens(text),
        "emoji_count": count_emoji(text),
        "digit_count": count_digits(text),
        "date_pattern_count": count_dates(text),
        "has_wiki_markup": int(has_wiki_markup(text)),
        "wiki_markup_token_count": wiki_markup_token_count(text),
        "punct_density": punct_density(text),
        "doc_len_words": n_words,
        "doc_len_chars": n_chars,
    }
    for mark, cnt in pb.items():
        row[f"punct__{mark}"] = cnt
    return row


def build_feature_table(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    rows = [extract_row(t) for t in df[text_col]]
    feat = pd.DataFrame(rows, index=df.index)
    keep_cols = ["text_id", "domain", "label", "generator", "generation_mode", "split"]
    meta = df[[c for c in keep_cols if c in df.columns]]
    return pd.concat([meta, feat], axis=1)


BASE_FEATURES = [
    "latin_char_ratio", "latin_token_count", "emoji_count", "digit_count",
    "date_pattern_count", "has_wiki_markup", "wiki_markup_token_count",
    "punct_density", "doc_len_words", "doc_len_chars",
]
PUNCT_MARK_FEATURES = [f"punct__{m}" for m in _PUNCT_MARKS]
ALL_FEATURES = BASE_FEATURES + PUNCT_MARK_FEATURES
