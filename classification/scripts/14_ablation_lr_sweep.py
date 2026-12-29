"""
Artefact ablation, step 3: SinhalaBERTo at every learning rate on every corpus version,
so that a version difference cannot come from the LR search picking different rates.
Adapted from the artefact-ablation study: it runs whichever rates 13_ablation_train.py
did not select (3 seeds each), then compares versions rate by rate with a
pair-clustered bootstrap.

Resumable. Outputs in results/<version>/ablation_lr_sweep/.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd

from data_utils import CORPUS_VERSIONS, RESULTS, load_corpus_version, load_runs, pred_path, splits
from stats_utils import boot_p, ci95, pair_members, paired_bootstrap
from train import Engine, LR_CANDIDATES, SEEDS_MAIN

MODEL = "SinhalaBERTo"
ABL = os.path.join(RESULTS, "ablation")
OUT = os.path.join(RESULTS, "ablation_lr_sweep")
os.makedirs(OUT, exist_ok=True)


def main():
    budget = json.load(open(os.path.join(ABL, "max_length_by_model.json")))
    best = json.load(open(os.path.join(ABL, "best_lr_by_condition.json")))
    corpora = {v: load_corpus_version(v) for v in CORPUS_VERSIONS}
    engine = Engine(OUT, budget)
    for version in CORPUS_VERSIONS:
        tr, dv, te = splits(corpora[version])
        for lr in LR_CANDIDATES:
            if np.isclose(lr, best[version][MODEL]):
                continue
            for seed in SEEDS_MAIN:
                engine.run(MODEL, tr, dv, te, seed=seed, lr=lr, tag=f"sweep_{version}")

    te = splits(corpora["raw"])[2]
    preds, scores = {}, {}
    for version in CORPUS_VERSIONS:
        for lr in LR_CANDIDATES:
            chosen = np.isclose(lr, best[version][MODEL])
            folder, phase = (ABL, f"main_{version}") if chosen else (OUT, f"sweep_{version}")
            runs = load_runs(folder, phase)
            runs = runs[(runs.Model == MODEL) & np.isclose(runs.lr, lr)].sort_values("seed")
            preds[(version, lr)] = np.stack([np.load(pred_path(folder, r)) for r in runs.run_id])
            scores[(version, lr)] = runs.macro_f1

    boot = paired_bootstrap(te.label.values, preds, pair_members(te.group.values), n_boot=5000, seed=0)
    table = pd.DataFrame([{"version": v, "lr": lr, "n_seeds": len(s), "macro_f1": round(s.mean(), 4),
                           "seed_std": round(s.std(), 4)} for (v, lr), s in scores.items()])
    contrasts = []
    for a, b in (("raw", "normalized"), ("normalized", "normalized_length_matched")):
        for lr in LR_CANDIDATES:
            diff = boot[(a, lr)]["boot"] - boot[(b, lr)]["boot"]
            low, high = ci95(diff)
            contrasts.append({"contrast": f"{a} - {b}", "lr": lr,
                              "difference": round(boot[(a, lr)]["point"] - boot[(b, lr)]["point"], 4),
                              "ci95_low": round(low, 4), "ci95_high": round(high, 4),
                              "boot_p": round(boot_p(diff), 4)})
    contrasts = pd.DataFrame(contrasts)

    table.to_csv(os.path.join(OUT, "lr_sweep.csv"), index=False)
    contrasts.to_csv(os.path.join(OUT, "paired_contrasts.csv"), index=False)
    with open(os.path.join(OUT, "LR_SWEEP.md"), "w") as f:
        f.write(f"# {MODEL}: learning-rate sweep by corpus version\n\n{table.to_markdown(index=False)}\n\n"
                f"## Paired contrasts\n\n{contrasts.to_markdown(index=False)}\n")
    print(table.to_string(index=False))
    print(contrasts.to_string(index=False))


if __name__ == "__main__":
    main()
