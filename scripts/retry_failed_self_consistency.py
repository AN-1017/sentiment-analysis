#!/usr/bin/env python3
"""Re-run only the reviews that failed in an exp-05 self-consistency results file.

A run that hits API errors (for example 429 "no credits remaining") saves those
reviews with final_sentiment == "error". This script re-runs just those reviews
with the same pipeline, prompt, model and temperature, writes them back into the
same results file, and rebuilds its metrics file. Successful reviews are not
re-run, so no money is spent twice. The original file is kept once as
<name>.before_retry.csv.

Usage (from the repository root):
    python scripts/retry_failed_self_consistency.py <results_csv> [--env-file <path>] [--concurrency <n>]

The temperature is read from the file name (e.g. "_t0.7"); a file without a tag
was run at temperature 0. Run the command again if some reviews still fail.
"""
import argparse
import asyncio
import re
import shutil
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sentiment_analysis_self_consistency_async as sc  # noqa: E402

OUT_COLS = ["sentiment", "reasoning", "final_sentiment", "final_reasoning"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_csv")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--concurrency", type=int, default=20)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    path = Path(args.results_csv)
    m = re.search(r"_t([0-9.]+)_", path.name)
    temperature = float(m.group(1)) if m else 0.0

    df = pd.read_csv(path)
    failed = df.index[df["final_sentiment"].astype(str).str.strip() == "error"].tolist()
    print(f"{path.name}: {len(df):,} reviews, {len(failed):,} failed; temperature={temperature:g}", flush=True)
    if not failed:
        print("Nothing to retry.")
        return

    backup = path.with_name(path.stem + ".before_retry.csv")
    if not backup.exists():
        shutil.copyfile(path, backup)
        print(f"Original kept   → {backup}", flush=True)

    load_dotenv(args.env_file, override=True) if args.env_file else load_dotenv(override=True)
    llm = sc.ChatOpenAI(model="gpt-4o-mini", temperature=temperature, max_tokens=1024)
    graph = sc._build_graph(llm)
    inputs = [{"review_text": str(df.at[i, "Review_text"])} for i in failed]
    chk = path.with_name(path.stem + "_retry_checkpoint.csv")
    done = sc._load_checkpoint(str(chk))
    results, errors = asyncio.run(sc._run_concurrent(graph, inputs, args.concurrency, done, str(chk)))

    fixed = 0
    for i, res in zip(failed, results):
        if res.get("final_sentiment") == "error":
            continue
        for col in OUT_COLS:
            v = res[col]
            df.at[i, col] = str(v) if isinstance(v, list) else v
        fixed += 1

    df.to_csv(path, index=False)
    md = sc._build_metrics_md(df, "data/full_dataset.csv", temperature)
    path.with_name(path.name.replace("_results_", "_metrics_")).with_suffix(".md").write_text(md, encoding="utf-8")
    if chk.exists():
        chk.unlink()
    left = int((df["final_sentiment"].astype(str).str.strip() == "error").sum())
    print(f"Retried {len(failed):,}: {fixed:,} now done, {left:,} still failed.", flush=True)
    print("Run this command again to retry the rest." if left else "All reviews complete; ready for the analysis.", flush=True)


if __name__ == "__main__":
    main()
