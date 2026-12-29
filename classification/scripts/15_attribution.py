"""
Task 2, generator attribution (paper Section 5.3): which of the three generators wrote
an AI text? Written from the paper's description; it is not the original code.

From the paper: all 4,497 AI texts, split by source; six encoders; maximum length 512
(longer texts truncated); LR 2e-5; up to 15 epochs with early stopping; five seeds.
Also: XLM-R again at LR 1e-5 with 20% warm-up; LaBSE on the first 100 and 250 words;
LaBSE and SinBERT-large with one domain left out of training.

Choices the paper does not state, so check them against the original runs:
  - text: the normalized training corpus, as in Task 1 (--raw for the published text)
  - splits: the dataset's own (3,147 / 675 / 675)
  - seeds 42, 123, 2026, 7, 314; batch 16; early-stopping patience 2; 10% warm-up
  - word limits apply to training, dev and test text alike
  - leave-one-domain-out: train and dev on two domains, test on the third domain's test
    split, seed 42

Resumable. --analyse-only rebuilds the tables. Outputs in results/<version>/attribution/.
"""
import argparse
import gc
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from data_utils import RESULTS, load_corpus, load_dataset_df, load_runs, pred_path

OUT = os.path.join(RESULTS, "attribution")
RUNS = os.path.join(OUT, "runs.csv")

ENCODERS = {
    "LaBSE": "sentence-transformers/LaBSE",
    "SinBERT-large": "NLPC-UOM/SinBERT-large",
    "SinBERT-small": "NLPC-UOM/SinBERT-small",
    "XLM-R": "xlm-roberta-base",
    "mBERT": "bert-base-multilingual-cased",
    "MuRIL": "google/muril-base-cased",
}
GENERATORS = ["gpt-4o", "deepseek-v3", "gemini-2.5-pro"]
DOMAINS = ["news", "social_media", "wikipedia"]
SEEDS = [42, 123, 2026, 7, 314]
MAX_LENGTH, BATCH, MAX_EPOCHS, PATIENCE, LR, WARMUP = 512, 16, 15, 2, 2e-5, 0.1


def load_ai(raw: bool) -> pd.DataFrame:
    """The AI texts only, labelled by generator, in a fixed order."""
    df = load_dataset_df() if raw else load_corpus()
    df = df[df.label == 1].copy()
    df["target"] = df.generator.map({g: i for i, g in enumerate(GENERATORS)})
    assert df.target.notna().all() and len(df) == 4497, f"expected 4,497 AI texts, got {len(df)}"
    df["target"] = df.target.astype(int)
    return df.sort_values(["split", "text_id"], kind="mergesort").reset_index(drop=True)


def select(df, words=None, held_out=None):
    """train, dev, test for one condition."""
    if words:
        df = df.assign(text=df.text.map(lambda t: " ".join(t.split()[:words])))
    train, dev, test = (df[df.split == s] for s in ("train", "dev", "test"))
    if held_out:
        train, dev = train[train.domain != held_out], dev[dev.domain != held_out]
        test = test[test.domain == held_out]
    return tuple(part.reset_index(drop=True) for part in (train, dev, test))


def plan():
    """(phase, encoder, lr, warmup, seed, words, held_out)"""
    jobs = [("main", e, LR, WARMUP, s, None, None) for e in ENCODERS for s in SEEDS]
    jobs += [("xlmr_low_lr", "XLM-R", 1e-5, 0.2, s, None, None) for s in SEEDS]
    jobs += [(f"first{n}", "LaBSE", LR, WARMUP, s, n, None) for n in (100, 250) for s in SEEDS]
    jobs += [(f"lodo_{d}", e, LR, WARMUP, 42, None, d) for e in ("LaBSE", "SinBERT-large") for d in DOMAINS]
    return jobs


def run_id(phase, encoder, lr, seed):
    return f"{phase}|{encoder}|lr{lr}|seed{seed}"


def train_one(job, df):
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                              TrainingArguments, set_seed)

    phase, encoder, lr, warmup, seed, words, held_out = job
    rid = run_id(phase, encoder, lr, seed)
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(ENCODERS[encoder], use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(ENCODERS[encoder], num_labels=len(GENERATORS))

    def encode(part):
        ds = Dataset.from_dict({"text": list(part.text), "labels": list(part.target)})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=MAX_LENGTH),
                      batched=True, remove_columns=["text"])

    train, dev, test = select(df, words, held_out)

    def metrics(p):
        logits = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
        return {"macro_f1": f1_score(p.label_ids, logits.argmax(axis=1), average="macro")}

    work = tempfile.mkdtemp(prefix="said_attr_")
    args = TrainingArguments(
        output_dir=work, learning_rate=lr, per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=64, num_train_epochs=MAX_EPOCHS, weight_decay=0.01,
        max_grad_norm=1.0, save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="macro_f1", greater_is_better=True, seed=seed, fp16=True,
        logging_steps=100, report_to="none", disable_tqdm=True, eval_strategy="epoch",
        save_strategy="epoch", warmup_steps=warmup, lr_scheduler_type="linear")
    try:
        trainer = Trainer(model=model, args=args, train_dataset=encode(train), eval_dataset=encode(dev),
                          data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
                          callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE)])
        trainer.train()
        dev_f1 = trainer.evaluate()["eval_macro_f1"]
        logits = trainer.predict(encode(test)).predictions
    finally:
        shutil.rmtree(work, ignore_errors=True)
    pred = (logits[0] if isinstance(logits, tuple) else logits).argmax(axis=1)
    np.save(pred_path(OUT, rid), pred)
    row = {"run_id": rid, "phase": phase, "Model": encoder, "lr": lr, "seed": seed,
           "epochs_used": round(trainer.state.epoch, 2), "n_train": len(train), "n_test": len(test),
           "dev_macro_f1": dev_f1, "macro_f1": f1_score(test.target, pred, average="macro"),
           "accuracy": accuracy_score(test.target, pred)}
    pd.DataFrame([row]).to_csv(RUNS, mode="a", index=False, header=not os.path.exists(RUNS))
    print(f"{rid}: test macro-F1 {row['macro_f1']:.4f}", flush=True)
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()


def analyse(df):
    from transformers import AutoTokenizer

    runs = load_runs(OUT)
    table = runs.groupby(["phase", "Model"])[["accuracy", "macro_f1"]].agg(["mean", "std", "count"]).round(4)
    table.columns = ["_".join(c) for c in table.columns]
    table.reset_index().to_csv(os.path.join(OUT, "summary.csv"), index=False)

    truncated = []
    for name, hf in ENCODERS.items():
        tok = AutoTokenizer.from_pretrained(hf, use_fast=True)
        lengths = [len(ids) for ids in tok(list(df.text), truncation=False)["input_ids"]]
        truncated.append({"Model": name, "share_over_512_tokens": round(np.mean(np.array(lengths) > MAX_LENGTH), 4)})
    truncated = pd.DataFrame(truncated)
    truncated.to_csv(os.path.join(OUT, "truncation.csv"), index=False)

    # main runs: scores per domain and per generator, and confusion counts, averaged over seeds
    test = select(df)[2]
    per_domain, per_class, confusion = [], [], []
    for r in runs[runs.phase == "main"].itertuples():
        pred = np.load(pred_path(OUT, r.run_id))
        for domain in DOMAINS:
            mask = (test.domain == domain).to_numpy()
            per_domain.append({"Model": r.Model, "domain": domain,
                               "macro_f1": f1_score(test.target[mask], pred[mask], average="macro")})
        precision, recall, f1, _ = precision_recall_fscore_support(test.target, pred, labels=[0, 1, 2],
                                                                   zero_division=0)
        per_class += [{"Model": r.Model, "generator": g, "precision": precision[i], "recall": recall[i],
                       "f1": f1[i]} for i, g in enumerate(GENERATORS)]
        counts = confusion_matrix(test.target, pred, labels=[0, 1, 2])
        confusion += [{"Model": r.Model, "true": a, "predicted": b, "count": counts[i, j]}
                      for i, a in enumerate(GENERATORS) for j, b in enumerate(GENERATORS)]
    for name, rows, keys in (("by_domain", per_domain, ["Model", "domain"]),
                             ("by_generator", per_class, ["Model", "generator"]),
                             ("confusion_counts", confusion, ["Model", "true", "predicted"])):
        if rows:
            pd.DataFrame(rows).groupby(keys, sort=False).mean().round(4).reset_index().to_csv(
                os.path.join(OUT, f"{name}.csv"), index=False)

    with open(os.path.join(OUT, "ATTRIBUTION.md"), "w") as f:
        f.write("# Task 2: generator attribution\n\nChance macro-F1 is 0.333.\n\n"
                f"{table.reset_index().to_markdown(index=False)}\n\n## Truncation\n\n"
                f"{truncated.to_markdown(index=False)}\n")
    print(table.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="use the published text, not the normalized corpus")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="list the runs and split sizes; train nothing")
    args = ap.parse_args()

    df = load_ai(args.raw)
    if args.dry_run:
        for job in plan():
            train, dev, test = select(df, job[5], job[6])
            print(run_id(job[0], job[1], job[2], job[4]), len(train), len(dev), len(test))
        print(len(plan()), "runs")
        return
    os.makedirs(OUT, exist_ok=True)
    if not args.analyse_only:
        for job in plan():
            done = os.path.exists(RUNS) and run_id(job[0], job[1], job[2], job[4]) in set(pd.read_csv(RUNS).run_id)
            if not done:
                train_one(job, df)
    analyse(df)


if __name__ == "__main__":
    main()
