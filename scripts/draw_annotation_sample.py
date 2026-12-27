"""Draw the stratified human-annotation sample (ICSCA 2027 revision, comment 1).

Usage: python draw_annotation_sample.py <repo_root>
Writes to <repo_root>/annotation/:
  annotation_key.csv   - review_id with gold label, rating, Recommended IND (do NOT give to annotators)
  annotation_items.csv - review_id + review text only, shuffled (what annotators see)
"""
import sys, pathlib
import pandas as pd

SEED = 0
PER_CLASS = {"neutral": 150, "good": 75, "poor": 75}

root = pathlib.Path(sys.argv[1])
df = pd.read_csv(root / "results/full_dataset/exp01b_full_dataset_results_20261018_220442.csv")
df = df.rename(columns={"Unnamed: 0": "review_id"})
assert len(df) == 22641 and df.review_id.is_unique

parts = [df[df.Sentiment == lab].sample(n=n, random_state=SEED) for lab, n in PER_CLASS.items()]
sample = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)  # shuffle so classes are mixed
sample.insert(0, "item_no", range(1, len(sample) + 1))

out = root / "annotation"; out.mkdir(exist_ok=True)
sample[["item_no", "review_id", "Sentiment", "Rating", "Recommended IND"]].to_csv(out / "annotation_key.csv", index=False, lineterminator="\n")
sample[["item_no", "review_id", "Review_text"]].to_csv(out / "annotation_items.csv", index=False, lineterminator="\n")
print(sample.Sentiment.value_counts().to_dict(), "| neutral recommended:",
      sample.loc[sample.Sentiment == "neutral", "Recommended IND"].value_counts().to_dict())
