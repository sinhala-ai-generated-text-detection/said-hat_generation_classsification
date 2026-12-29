"""
Artefact diagnostics (no training): single-feature ROC-AUC (paper Section 4.2).

Computes, for every document: Latin-script ratio & token count, emoji count,
digit count & date-like-pattern count, Wikipedia-markup presence (flagged
specifically on the human side), punctuation density with a per-mark
breakdown, and document length in words/chars.

Reports per class (human/AI), per domain, and per mode, with single-feature
ROC-AUC for each feature against the human/AI label. Flags any feature with
AUC above 0.80 (in either direction) as a likely artifact.

Outputs into results/<version>/diagnostics/:
  - feature_table.parquet     one row per document, every diagnostic feature
  - auc_overall.csv           single-feature AUC over the whole corpus
  - auc_by_domain.csv         AUC broken out by domain
  - auc_by_mode.csv           AUC broken out by generation_mode
  - class_summary.csv         per class/domain/mode mean of every feature
  - wiki_markup_human_side.csv  the human-side wiki-markup check
  - DIAGNOSTICS.md            human-readable report
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data_utils import RESULTS, load_dataset_df, verify_pairing_and_splits
from diagnostics import build_feature_table, ALL_FEATURES, BASE_FEATURES

RESULTS_DIR = os.path.join(RESULTS, "diagnostics")
os.makedirs(RESULTS_DIR, exist_ok=True)

AUC_FLAG_THRESHOLD = 0.80


def _auc_rows_for_subset(sub: pd.DataFrame, feature_cols: list[str], extra: dict) -> list[dict]:
    rows = []
    if sub.label.nunique() < 2:
        return rows
    for feat in feature_cols:
        vals = sub[feat].values
        if np.all(vals == vals[0]):
            auc = 0.5
        else:
            auc = roc_auc_score(sub.label.values, vals)
        row = {"feature": feat, "auc": round(float(auc), 4),
               "auc_abs": round(float(max(auc, 1 - auc)), 4),
               "higher_in": "AI" if auc >= 0.5 else "human",
               "likely_artifact": bool(max(auc, 1 - auc) >= AUC_FLAG_THRESHOLD),
               "n": len(sub)}
        row.update(extra)
        rows.append(row)
    return rows


def single_feature_auc(df: pd.DataFrame, feature_cols: list[str], group_cols: list[str] | None = None) -> pd.DataFrame:
    """AUC of `label` (1=AI) predicted by each raw feature value, optionally
    broken out by group_cols (e.g. ['domain']). AUC is reported as computed
    (feature value as the score); a value far from 0.5 in EITHER direction
    is diagnostic, so we also report the "flipped" AUC = max(auc, 1-auc)
    and which class the feature is higher for."""
    rows = []
    groups = df.groupby(group_cols) if group_cols else [(None, df)]
    for key, sub in groups:
        extra = {}
        if group_cols:
            for gc, gv in zip(group_cols, key if isinstance(key, tuple) else (key,)):
                extra[gc] = gv
        rows.extend(_auc_rows_for_subset(sub, feature_cols, extra))
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("auc_abs", ascending=False)
    return out


def single_feature_auc_by_mode(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """AI text only has a meaningful generation_mode label (human rows are
    all 'human'), so a straight groupby('generation_mode') degenerates into
    single-class groups. Instead, for every domain x AI-mode combination we
    compare that mode's AI documents against the SAME domain's human
    documents — the natural human/AI contrast a mode-level artifact would
    show up in."""
    rows = []
    for dom in sorted(df.domain.unique()):
        dom_df = df[df.domain == dom]
        human = dom_df[dom_df.label == 0]
        for mode in sorted(m for m in dom_df.generation_mode.unique() if m != "human"):
            ai = dom_df[(dom_df.label == 1) & (dom_df.generation_mode == mode)]
            sub = pd.concat([human, ai])
            rows.extend(_auc_rows_for_subset(sub, feature_cols, {"domain": dom, "generation_mode": mode}))
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("auc_abs", ascending=False)
    return out


def main():
    df = load_dataset_df()
    verify_pairing_and_splits(df)
    print(f"loaded {len(df)} docs")

    feat = build_feature_table(df)
    feat.to_parquet(os.path.join(RESULTS_DIR, "feature_table.parquet"))
    print("feature table built:", feat.shape)

    # ---- AUCs -------------------------------------------------------
    auc_overall = single_feature_auc(feat, ALL_FEATURES)
    auc_overall.to_csv(os.path.join(RESULTS_DIR, "auc_overall.csv"), index=False)

    auc_by_domain = single_feature_auc(feat, BASE_FEATURES, ["domain"])
    auc_by_domain.to_csv(os.path.join(RESULTS_DIR, "auc_by_domain.csv"), index=False)

    auc_by_mode = single_feature_auc_by_mode(feat, BASE_FEATURES)
    auc_by_mode.to_csv(os.path.join(RESULTS_DIR, "auc_by_mode.csv"), index=False)

    # ---- class / domain / mode summary of raw feature means --------
    summary = (feat.groupby(["domain", "label"])[BASE_FEATURES]
               .mean().round(4))
    summary.to_csv(os.path.join(RESULTS_DIR, "class_summary.csv"))

    mode_summary = (feat.groupby(["generation_mode"])[BASE_FEATURES]
                    .mean().round(4))
    mode_summary.to_csv(os.path.join(RESULTS_DIR, "mode_summary.csv"))

    # ---- Wikipedia markup, human side specifically ------------------
    wiki_human = (feat[feat.label == 0]
                  .groupby("domain")
                  .agg(n_docs=("has_wiki_markup", "size"),
                       n_with_markup=("has_wiki_markup", "sum"),
                       pct_with_markup=("has_wiki_markup", "mean"),
                       mean_markup_tokens=("wiki_markup_token_count", "mean")))
    wiki_human["pct_with_markup"] = (wiki_human["pct_with_markup"] * 100).round(2)
    wiki_human = wiki_human.round(4)
    wiki_human.to_csv(os.path.join(RESULTS_DIR, "wiki_markup_human_side.csv"))

    wiki_ai = (feat[feat.label == 1]
               .groupby("domain")
               .agg(n_docs=("has_wiki_markup", "size"),
                    n_with_markup=("has_wiki_markup", "sum"),
                    pct_with_markup=("has_wiki_markup", "mean")))
    wiki_ai["pct_with_markup"] = (wiki_ai["pct_with_markup"] * 100).round(2)

    # ---- flagged artifacts -------------------------------------------
    flagged = auc_overall[auc_overall.likely_artifact]

    # ---- markdown report ----------------------------------------------
    lines = []
    lines.append("# Artefact diagnostics\n")
    lines.append(f"Corpus: {len(df)} documents ({df.label.eq(0).sum()} human / {df.label.eq(1).sum()} AI), "
                 f"across domains {sorted(df.domain.unique())}.\n")

    lines.append("## Single-feature ROC-AUC (overall, sorted by |AUC-0.5|)\n")
    lines.append(auc_overall.to_markdown(index=False))
    lines.append("")

    lines.append(f"\n## Features flagged as likely artifacts (|AUC| >= {AUC_FLAG_THRESHOLD})\n")
    if len(flagged):
        lines.append(flagged.to_markdown(index=False))
    else:
        lines.append("None.")
    lines.append("")

    lines.append("\n## Single-feature AUC by domain (base features only)\n")
    piv = auc_by_domain.pivot_table(index="feature", columns="domain", values="auc_abs")
    lines.append(piv.round(3).to_markdown())
    lines.append("")

    lines.append("\n## Single-feature AUC by domain x generation mode, vs. that domain's human text (base features only)\n")
    piv2 = auc_by_mode.pivot_table(index="feature", columns=["domain", "generation_mode"], values="auc_abs")
    lines.append(piv2.round(3).to_markdown())
    lines.append("")

    lines.append("\n## Wikipedia markup — HUMAN side, by domain\n")
    lines.append(wiki_human.to_markdown())
    lines.append("")
    lines.append("\n## Wikipedia markup — AI side, by domain (for comparison)\n")
    lines.append(wiki_ai.round(4).to_markdown())
    lines.append("")

    lines.append("\n## Mean feature value per class per domain\n")
    lines.append(summary.to_markdown())
    lines.append("")

    lines.append("\n## Mean feature value per generation mode\n")
    lines.append(mode_summary.to_markdown())
    lines.append("")

    report = "\n".join(lines)
    with open(os.path.join(RESULTS_DIR, "DIAGNOSTICS.md"), "w") as f:
        f.write(report)

    print("\n" + "=" * 70)
    print("DIAGNOSTICS DONE")
    print(f"flagged artifacts (AUC >= {AUC_FLAG_THRESHOLD}): {len(flagged)}")
    if len(flagged):
        print(flagged[["feature", "auc", "higher_in"]].to_string(index=False))
    print(f"report -> {os.path.join(RESULTS_DIR, 'DIAGNOSTICS.md')}")


if __name__ == "__main__":
    main()
