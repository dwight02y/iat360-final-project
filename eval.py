"""Run the test set through the chatbot and produce a scoring sheet + automatic metrics.

Test CSV columns:  id, category, slang_sentence, reference [, note]
  (several CSV files can be given, e.g. one per team member: tests/*.csv)
  (reference = your own standard-English translation; leave it empty if you
   only want manual scoring)

Usage:
  GEMINI_API_KEY=... python eval.py tests/*.csv --modes rag,no_rag --out results.csv

Outputs:
  results.csv   one row per (test case, mode) with empty columns for manual scores:
                meaning_score (0 wrong / 1 partly / 2 correct), slang_left (0/1),
                hallucination (0/1), notes
  metrics.json  BLEU and chrF per mode (and per category) when references exist
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import core as app

MODES = {"rag": app.TOP_K, "no_rag": 0}


def leakage_check(test: pd.DataFrame, threshold: float = 0.95):
    """Test sentences must not be in the RAG index, or retrieval just copies the answer."""
    r = app.get_retriever()
    hits = []
    for _, row in test.iterrows():
        top = r.search(app.clean_input(row.slang_sentence), 1)[0]
        if top["score"] >= threshold:
            hits.append((row.id, row.slang_sentence, top["slang"], round(top["score"], 3)))
    return hits


def run_one(text, k, sleep, retries=6):
    for attempt in range(retries):
        try:
            res = app.translate(text, k=k, raise_errors=True)
            time.sleep(sleep)
            return res
        except app.RateLimitedError:
            wait = 20 * (attempt + 1)
            print(f"  rate limited, waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError("Still rate limited after several retries")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test_csv", nargs="+", help="one or more test CSV files")
    ap.add_argument("--modes", default="rag,no_rag")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--sleep", type=float, default=8.0, help="seconds between calls (free tier)")
    args = ap.parse_args()

    test = pd.concat([pd.read_csv(p).assign(file=os.path.basename(p)) for p in args.test_csv],
                     ignore_index=True)
    test["id"] = test["id"].astype(str)
    dup_ids = test[test.id.duplicated(keep=False)]
    if len(dup_ids):
        raise SystemExit(f"Duplicate ids, make them unique first:\n{dup_ids[['file', 'id']]}")
    dup_txt = test[test.slang_sentence.str.strip().str.lower().duplicated(keep=False)]
    if len(dup_txt):
        print(f"WARNING: same sentence appears more than once:\n{dup_txt[['file', 'id', 'slang_sentence']]}")
    print(f"{len(test)} test cases from {len(args.test_csv)} file(s); by category:")
    print(test.category.value_counts().to_string())
    if "reference" not in test:
        test["reference"] = ""
    test["reference"] = test["reference"].fillna("")
    if "note" not in test:
        test["note"] = ""
    test["note"] = test["note"].fillna("")

    leaks = leakage_check(test)
    if leaks:
        print(f"WARNING: {len(leaks)} test sentences are (almost) in the RAG index:")
        for l in leaks:
            print("  ", l)

    rows = []
    for mode in args.modes.split(","):
        k = MODES[mode]
        print(f"== mode {mode} (k={k})")
        for _, t in test.iterrows():
            res = run_one(t.slang_sentence, k, args.sleep)
            rows.append({
                "id": t.id, "category": t.category, "mode": mode,
                "input": t.slang_sentence, "reference": t.reference, "note": t.note,
                "output": res["translation"] or res["error"], "slang_explained": res["slang"],
                "top_similarity": round(res["examples"][0]["score"], 3) if res["examples"] else "",
                "refused": res["refused"],
                "meaning_score": "", "slang_left": "", "hallucination": "", "notes": "",
            })
            print(f"  {t.id}: {rows[-1]['output'][:80]}")
            pd.DataFrame(rows).to_csv(args.out, index=False)  # save as we go

    out = pd.DataFrame(rows)
    metrics = {}
    has_ref = out.reference.str.len() > 0
    if has_ref.any():
        import sacrebleu

        def score(df):
            hyp, ref = df.output.tolist(), [df.reference.tolist()]
            return {"n": len(df), "BLEU": round(sacrebleu.corpus_bleu(hyp, ref).score, 2),
                    "chrF": round(sacrebleu.corpus_chrf(hyp, ref).score, 2)}

        for mode, g in out[has_ref].groupby("mode"):
            metrics[mode] = {"overall": score(g),
                             "by_category": {c: score(gc) for c, gc in g.groupby("category")}}
        print(json.dumps({m: v["overall"] for m, v in metrics.items()}, indent=2))
    metrics["leakage_warnings"] = len(leaks)
    metrics_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "metrics.json")
    json.dump(metrics, open(metrics_path, "w"), indent=2)
    print(f"Saved {args.out} and {metrics_path}. Fill in the manual score columns next.")


if __name__ == "__main__":
    main()