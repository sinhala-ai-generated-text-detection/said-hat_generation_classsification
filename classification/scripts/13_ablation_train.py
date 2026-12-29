"""
Artefact ablation, step 2 (paper Section 5.2): retrain XLM-R base and SinhalaBERTo on
each corpus version from 12_ablation_corpora.py. Same protocol as 02_train_detection.py:
LR search over {2e-5, 3e-5, 5e-5} on dev macro-F1, then 3 seeds (42, 123, 2026).

Resumable. Run with --smoke-only for a quick check on a small slice.
Outputs in results/<version>/ablation/.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from data_utils import CORPUS_VERSIONS, MODELS as ALL_MODELS, RESULTS, load_corpus_version
from train import Engine, LR_CANDIDATES, SEEDS_MAIN, SEED_SEARCH, compute_max_length_by_model

MODELS = {name: ALL_MODELS[name] for name in ("XLM-R base", "SinhalaBERTo")}
ABLATION_DIR = os.path.join(RESULTS, "ablation")
os.makedirs(ABLATION_DIR, exist_ok=True)


def get_splits(df: pd.DataFrame):
    tr = df[df.split == "train"].reset_index(drop=True)
    dv = df[df.split == "dev"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    return tr, dv, te


def run_smoke(engine: Engine, raw_df: pd.DataFrame):
    print("\n" + "=" * 70)
    print("SMOKE TEST (small balanced slice, 3 epochs, both models)")
    print("=" * 70)
    small_tr = raw_df[raw_df.split == "train"].groupby(["domain", "label"], group_keys=False).head(150)
    small_dv = raw_df[raw_df.split == "dev"].groupby(["domain", "label"], group_keys=False).head(50)
    small_te = raw_df[raw_df.split == "test"].groupby(["domain", "label"], group_keys=False).head(50)
    ok = {}
    for nice in MODELS:
        print(f"\n--- smoke: {nice} ---")
        r, _ = engine.run(nice, small_tr, small_dv, small_te, seed=42, lr=2e-5, tag="smoke", epochs=3)
        ok[nice] = r["macro_f1"] > 0.60
        print(f"    test macro-F1 {r['macro_f1']:.4f}  -> {'OK' if ok[nice] else 'SUSPICIOUSLY LOW'}")
    if not all(ok.values()):
        raise RuntimeError(f"smoke test failed for: {[k for k, v in ok.items() if not v]}")
    print("\nsmoke test passed for all models.")


def run_condition(engine: Engine, version: str, tr, dv, te):
    print("\n" + "=" * 70)
    print(f"CONDITION: {version}")
    print("=" * 70)
    for nice in MODELS:
        print(f"\n--- LR search: {nice} | {version} ---")
        for lr in LR_CANDIDATES:
            r, _ = engine.run(nice, tr, dv, te, seed=SEED_SEARCH, lr=lr, tag=f"search_{version}")
            print(f"    lr={lr} dev={r['dev_macro_f1']:.4f} test={r['macro_f1']:.4f} "
                  f"epoch={r['epochs_used']} ({r['minutes']} min)")

        search = engine.load_runs(f"search_{version}")
        search_nice = search[search.Model == nice]
        best_lr = float(search_nice.loc[search_nice.dev_macro_f1.idxmax()].lr)
        print(f"    best_lr({nice}, {version}) = {best_lr}")

        best_lr_path = os.path.join(ABLATION_DIR, "best_lr_by_condition.json")
        best_lr_all = json.load(open(best_lr_path)) if os.path.exists(best_lr_path) else {}
        best_lr_all.setdefault(version, {})[nice] = best_lr
        json.dump(best_lr_all, open(best_lr_path, "w"), indent=2)

        print(f"\n--- main: {nice} | {version} | lr={best_lr} ---")
        for seed in SEEDS_MAIN:
            r, _ = engine.run(nice, tr, dv, te, seed=seed, lr=best_lr, tag=f"main_{version}")
            print(f"    seed={seed} dev={r['dev_macro_f1']:.4f} test={r['macro_f1']:.4f} "
                  f"epoch={r['epochs_used']} ({r['minutes']} min)")


def build_ablation_table(engine: Engine):
    main = engine.load_runs()
    main = main[main.phase.str.startswith("main_")]
    main = main.copy()
    main["version"] = main.phase.str.replace("main_", "", regex=False)

    overall = (main.groupby(["Model", "version"])
               .agg(n_seeds=("seed", "nunique"),
                    lr=("lr", "first"),
                    macro_f1_mean=("macro_f1", "mean"),
                    macro_f1_std=("macro_f1", "std"),
                    dev_macro_f1_mean=("dev_macro_f1", "mean"),
                    minutes_total=("minutes", "sum"))
               .round(4))
    overall.to_csv(os.path.join(ABLATION_DIR, "ablation_overall.csv"))

    # per-domain macro-F1: recompute from the per-document predictions log
    preds_path = os.path.join(engine.results_dir, "test_predictions.csv")
    per_domain_rows = []
    if os.path.exists(preds_path):
        from sklearn.metrics import f1_score
        preds = pd.read_csv(preds_path)
        preds = preds[preds.run_id.str.startswith("main_")]
        preds["version"] = preds.run_id.str.extract(r"^main_([a-z_]+)\|")
        preds["model"] = preds.run_id.str.extract(r"\|([^|]+)\|lr")
        preds["seed"] = preds.run_id.str.extract(r"seed(\d+)").astype(int)
        for (model, version, seed, domain), sub in preds.groupby(["model", "version", "seed", "domain"]):
            per_domain_rows.append({
                "Model": model, "version": version, "seed": seed, "domain": domain,
                "macro_f1": f1_score(sub.label, sub.prediction, average="macro"), "n": len(sub),
            })
    per_domain = pd.DataFrame(per_domain_rows)
    if len(per_domain):
        per_domain_summary = (per_domain.groupby(["Model", "version", "domain"])
                               .agg(macro_f1_mean=("macro_f1", "mean"),
                                    macro_f1_std=("macro_f1", "std"),
                                    n_seeds=("seed", "nunique")).round(4))
        per_domain_summary.to_csv(os.path.join(ABLATION_DIR, "ablation_per_domain.csv"))
    else:
        per_domain_summary = pd.DataFrame()

    # drop-from-raw table
    drop_rows = []
    for model, grp in overall.reset_index().groupby("Model"):
        grp = grp.set_index("version")
        if "raw" not in grp.index:
            continue
        raw_f1 = grp.loc["raw", "macro_f1_mean"]
        for version in grp.index:
            drop_rows.append({"Model": model, "version": version,
                               "macro_f1_mean": grp.loc[version, "macro_f1_mean"],
                               "drop_from_raw": round(raw_f1 - grp.loc[version, "macro_f1_mean"], 4)})
    drop_table = pd.DataFrame(drop_rows)
    drop_table.to_csv(os.path.join(ABLATION_DIR, "ablation_drop_from_raw.csv"), index=False)

    print("\n" + "=" * 70)
    print("ABLATION — overall macro-F1 by model x corpus version")
    print("=" * 70)
    print(overall.to_string())
    print("\nDrop from raw:")
    print(drop_table.to_string(index=False))
    if len(per_domain_summary):
        print("\nPer-domain macro-F1:")
        print(per_domain_summary.to_string())

    # ---- markdown report ----------------------------------------------
    lines = []
    lines.append("# Artefact ablation\n")
    lines.append("XLM-R base and SinhalaBERTo retrained on each of the three corpus versions "
                 "(raw / normalized / normalized_length_matched), 3 seeds each at the "
                 "dev-selected best learning rate. Window budget (per model, per domain) is "
                 "derived once from the RAW corpus and reused unchanged across all three "
                 "versions, so window size is not a confound.\n")
    lines.append("## Overall macro-F1 by model x corpus version (mean +/- std over 3 seeds)\n")
    lines.append(overall.reset_index().to_markdown(index=False))
    lines.append("")
    lines.append("\n## Drop from raw\n")
    lines.append(drop_table.to_markdown(index=False))
    lines.append("")
    if len(per_domain_summary):
        lines.append("\n## Per-domain macro-F1\n")
        lines.append(per_domain_summary.reset_index().to_markdown(index=False))
        lines.append("")
    with open(os.path.join(ABLATION_DIR, "ABLATION.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"\nreport -> {os.path.join(ABLATION_DIR, 'ABLATION.md')}")

    return overall, per_domain_summary, drop_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    corpora = {v: load_corpus_version(v) for v in CORPUS_VERSIONS}
    print("loaded and verified 3 corpus versions:", {k: len(v) for k, v in corpora.items()})

    budget_path = os.path.join(ABLATION_DIR, "max_length_by_model.json")
    if os.path.exists(budget_path):
        max_length_by_model = json.load(open(budget_path))
        print("reusing existing max_length_by_model.json")
    else:
        max_length_by_model = compute_max_length_by_model(MODELS, corpora["raw"])
        json.dump(max_length_by_model, open(budget_path, "w"), indent=2)
    print("window budget (derived once from RAW corpus, reused for all versions):")
    print(json.dumps(max_length_by_model, indent=2))

    engine = Engine(ABLATION_DIR, max_length_by_model, models=MODELS)

    if not args.skip_smoke:
        run_smoke(engine, corpora["raw"])
    if args.smoke_only:
        return

    for version in CORPUS_VERSIONS:
        tr, dv, te = get_splits(corpora[version])
        run_condition(engine, version, tr, dv, te)

    build_ablation_table(engine)
    print("\nABLATION DONE.")


if __name__ == "__main__":
    main()
