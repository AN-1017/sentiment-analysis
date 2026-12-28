#!/usr/bin/env python3
"""Analysis of exp-05 self-consistency voting at a non-zero temperature (review comment 5).

Usage (from the repository root):
    python scripts/temperature_self_consistency_analysis.py <results_csv>
        [--bootstrap 10000] [--permutations 10000] [--seed 0]

<results_csv> is the output of
    python scripts/sentiment_analysis_self_consistency_async.py data/full_dataset.csv --temperature 0.7

Pre-specified comparisons (Holm-corrected as one family of three), B minus A:
  C1 (primary)  single call at T (vote 1)    vs  majority vote at T
                -> does voting over sampled answers beat one sampled answer?
  C2            exp-01b (single call, T=0)   vs  majority vote at T
                -> does sampled voting beat the paper's reasoning baseline?
  C3            exp-05 (majority vote, T=0)  vs  majority vote at T
                -> does sampling change what voting achieves?
Vote 1 is the first of the five calls. The five calls are independent and
identically configured, so any one of them is a valid single-call sample at T;
the macro F1 of all five is also reported.

Uses the same macro-F1, paired bootstrap and permutation code as
scripts/revision_statistics.py. Invalid labels count as wrong. No LLM calls.
Writes results/full_dataset/temperature_self_consistency_<tag>.md and .csv.
A pilot file (fewer than 22,641 rows) is compared with the first n rows of the
reference runs and labelled as a pilot.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_statistics import (  # noqa: E402
    BASE, EXPERIMENTS, LABELS, encode, f1_from_confusion, paired_contingency,
    score_pair_counts, bootstrap_ci, permutation_p, holm_adjust,
)

FULL_N = 22641
NAMES = {"good": "Positive", "neutral": "Neutral", "poor": "Negative"}


def norm_text(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.split().str.join(" ")


def parse_votes(col: pd.Series) -> list[list[str]]:
    out = []
    for v in col.fillna("[]").astype(str):
        try:
            votes = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            votes = []
        out.append([str(x).strip().lower() for x in votes] if isinstance(votes, list) else [])
    return out


def pattern(votes: list[str]) -> str:
    if len(votes) != 5:
        return "incomplete"
    counts = sorted(Counter(votes).values(), reverse=True)
    return "-".join(map(str, counts))


def scores(truth: np.ndarray, pred: np.ndarray) -> dict:
    conf = np.bincount(truth * 4 + pred, minlength=16).reshape(4, 4)[:3]
    tp = np.diag(conf[:, :3])
    denom = conf.sum(1) + conf[:, :3].sum(0)
    f1 = np.divide(2 * tp, denom, out=np.zeros(3), where=denom != 0)
    return {"macro_f1": float(f1_from_confusion(conf)), **{f"f1_{l}": float(f1[i]) for i, l in enumerate(LABELS)},
            "accuracy": float((truth == pred).mean()), "invalid": int((pred == 3).sum()), "correct": int((truth == pred).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_csv")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    path = Path(args.results_csv)
    run = pd.read_csv(path)
    m = re.search(r"_t([0-9.]+)", path.name)
    temp = m.group(1) if m else "?"
    n = len(run)
    pilot = n < FULL_N
    n_err = int((run["final_sentiment"].astype(str).str.strip() == "error").sum())
    if n_err:
        sys.exit(f"{n_err:,} reviews failed in this run (final_sentiment == 'error'). Re-run them first:\n"
                 f"    python scripts/retry_failed_self_consistency.py {path}")

    ref01b = pd.read_csv(BASE / EXPERIMENTS["exp-01b"][0]).head(n)
    ref05 = pd.read_csv(BASE / EXPERIMENTS["exp-05"][0]).head(n)
    for name, ref in (("exp-01b", ref01b), ("exp-05", ref05)):
        if not norm_text(run["Review_text"]).equals(norm_text(ref["Review_text"])):
            sys.exit(f"Review_text does not line up with {name}; check the input file.")
        if not run["Sentiment"].astype(str).equals(ref["Sentiment"].astype(str)):
            sys.exit(f"Sentiment labels do not line up with {name}.")
    truth = encode(run["Sentiment"])

    votes_t = parse_votes(run["sentiment"])
    votes_0 = parse_votes(ref05["sentiment"])
    vote_cols = [encode(pd.Series([v[k] if len(v) > k else "" for v in votes_t])) for k in range(5)]
    preds = {
        "exp-01b": encode(ref01b[EXPERIMENTS["exp-01b"][1]]),
        "exp-05": encode(ref05["final_sentiment"]),
        "vote1": vote_cols[0],
        "majority_t": encode(run["final_sentiment"]),
    }

    # Descriptive table
    rows = [
        ("Exp-01b: single call", "0", 1, scores(truth, preds["exp-01b"])),
        ("Exp-05: majority of 5", "0", 5, scores(truth, preds["exp-05"])),
        (f"Single call (vote 1)", temp, 1, scores(truth, preds["vote1"])),
        (f"Exp-05: majority of 5", temp, 5, scores(truth, preds["majority_t"])),
    ]
    single_f1 = [scores(truth, v)["macro_f1"] for v in vote_cols]
    table = pd.DataFrame([{"configuration": a, "temperature": t, "calls": c, **s} for a, t, c, s in rows])

    # Vote diversity
    pat_t = Counter(pattern(v) for v in votes_t)
    pat_0 = Counter(pattern(v) for v in votes_0)
    order = ["5", "4-1", "3-2", "3-1-1", "2-2-1", "incomplete"]

    # Review-level change: vote 1 -> majority at T
    a, b = preds["vote1"], preds["majority_t"]
    fixed = int(((a != truth) & (b == truth)).sum()); broken = int(((a == truth) & (b != truth)).sum())

    # Pre-specified comparisons
    comps = [("C1 (primary)", "vote1", "majority_t", f"Single call at T={temp} vs majority of 5 at T={temp}"),
             ("C2", "exp-01b", "majority_t", f"Exp-01b (T=0) vs majority of 5 at T={temp}"),
             ("C3", "exp-05", "majority_t", f"Exp-05 (T=0) vs majority of 5 at T={temp}")]
    res = []
    for i, (cid, ka, kb, label) in enumerate(comps):
        counts = paired_contingency(truth, preds[ka], preds[kb])
        fa, fb = score_pair_counts(counts)
        lo, hi = bootstrap_ci(counts, args.bootstrap, np.random.default_rng(args.seed + 100 * i))
        p = permutation_p(counts, args.permutations, np.random.default_rng(args.seed + 100 * i + 1))
        res.append({"id": cid, "comparison": label, "macro_f1_A": float(fa), "macro_f1_B": float(fb),
                    "difference_B_minus_A": float(fb - fa), "CI_95_low": lo, "CI_95_high": hi, "p_two_sided": p})
    for r, adj in zip(res, holm_adjust([r["p_two_sided"] for r in res])):
        r["p_holm"] = adj
        r["significant_holm_0_05"] = adj < 0.05
    comp = pd.DataFrame(res)

    tag = f"t{temp}" + (f"_first{n}" if pilot else "")
    BASE.mkdir(parents=True, exist_ok=True)
    comp.to_csv(BASE / f"temperature_self_consistency_{tag}.csv", index=False, float_format="%.8f")

    L = [f"# Self-consistency voting at temperature {temp} (review comment 5)", ""]
    if pilot:
        L += [f"> **PILOT: first {n:,} reviews only. Not for the paper.**", ""]
    L += [f"Results file: `{path.name}` · Reviews: {n:,} · Bootstrap {args.bootstrap:,}, permutations {args.permutations:,}, seed {args.seed}", "",
          "## Performance", "",
          "| Configuration | Temp. | Calls | Macro F1 | Pos. F1 | Neu. F1 | Neg. F1 | Accuracy | Invalid |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in table.iterrows():
        L.append(f"| {r.configuration} | {r.temperature} | {r.calls} | {r.macro_f1:.4f} | {r.f1_good:.4f} | {r.f1_neutral:.4f} | "
                 f"{r.f1_poor:.4f} | {100*r.accuracy:.2f}% | {r.invalid} |")
    L += ["", f"Macro F1 of each of the five single calls at T={temp}: " + ", ".join(f"{x:.4f}" for x in single_f1)
          + f" (mean {np.mean(single_f1):.4f}, range {min(single_f1):.4f}–{max(single_f1):.4f}).", "",
          "## Vote diversity", "", f"| Vote split | T=0 (original) | T={temp} |", "|---|---:|---:|"]
    for k in order:
        if pat_0.get(k) or pat_t.get(k):
            L.append(f"| {k} | {pat_0.get(k,0):,} ({100*pat_0.get(k,0)/n:.1f}%) | {pat_t.get(k,0):,} ({100*pat_t.get(k,0)/n:.1f}%) |")
    L += ["", "2-2-1 splits are ties, broken by `Counter.most_common` (the label voted first).", "",
          f"## Vote 1 → majority at T={temp}", "",
          f"Majority corrected {fixed:,} of vote 1's errors and introduced {broken:,}; net {fixed - broken:+,} correct.", "",
          "## Pre-specified comparisons (Holm over C1–C3)", "",
          "| ID | Comparison (A vs B) | Macro F1 A | Macro F1 B | Δ (B−A) | 95% CI | p (2-sided) | Holm p |",
          "|---|---|---:|---:|---:|---|---:|---:|"]
    for r in res:
        L.append(f"| {r['id']} | {r['comparison']} | {r['macro_f1_A']:.4f} | {r['macro_f1_B']:.4f} | {r['difference_B_minus_A']:+.4f} | "
                 f"[{r['CI_95_low']:+.4f}, {r['CI_95_high']:+.4f}] | {r['p_two_sided']:.4f} | {r['p_holm']:.4f} |")
    L += ["", "Lack of statistical significance is not proof of equivalence."]
    md = BASE / f"temperature_self_consistency_{tag}.md"
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nSaved: {md}\nSaved: {BASE / f'temperature_self_consistency_{tag}.csv'}")


if __name__ == "__main__":
    main()
