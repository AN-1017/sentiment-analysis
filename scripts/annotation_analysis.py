"""Human-annotation analysis (ICSCA 2027 revision, comment 1).

Usage (from the repository root):
    python scripts/annotation_analysis.py <annotator_A.xlsx> <annotator_B.xlsx> [<adjudication.xlsx>]

Reports Cohen's kappa on the independent labels. With an adjudication file, the
final human label is the shared label where the annotators agreed and the
adjudicator's label where they disagreed, covering every item (main result);
without one, only reviews both annotators labelled the same (consensus) are used.
Compares the human labels with the rating-derived labels and rescores the six
configurations against both label sets. Because neutral reviews were oversampled, every subset-level figure is
reweighted to the full-data mix: a review from rating stratum k has weight
N_k / n_k (population count / consensus-subset count in that stratum).
Sensitivity: the consensus subset, and each annotator's labels alone.
Writes annotation/annotation_results.md and annotation/annotation_labels.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from revision_statistics import BASE, EXPERIMENTS, LABELS, encode  # noqa: E402

NAMES = {"exp-01": "Exp-01", "exp-01b": "Exp-01b", "exp-02": "Exp-02", "exp-03": "Exp-03", "exp-04": "Exp-04", "exp-05": "Exp-05"}


def read_labels(path):
    d = pd.read_excel(path, sheet_name="Labels")
    return d["Label"].astype("string").str.strip().str.lower(), d["Unsure (Y)"].notna()


def wscores(truth, pred, w):
    """Weighted per-class F1, macro F1 and accuracy. truth, pred in 0..3."""
    conf = np.zeros((3, 4))
    np.add.at(conf, (truth, pred), w)
    tp = np.diag(conf[:, :3]); denom = conf.sum(1) + conf[:, :3].sum(0)
    f1 = np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)
    return f1.mean(), f1, (w * (truth == pred)).sum() / w.sum()


def main():
    key = pd.read_csv(ROOT / "annotation" / "annotation_key.csv")
    a, ua = read_labels(sys.argv[1]); b, ub = read_labels(sys.argv[2])
    df = key.assign(A=a.values, B=b.values, unsure_A=ua.values, unsure_B=ub.values)
    pair = df.dropna(subset=["A", "B"])
    kappa = cohen_kappa_score(pair.A, pair.B, labels=list(LABELS))
    agree = float((pair.A == pair.B).mean())
    cons = pair[pair.A == pair.B].copy(); cons["human"] = cons.A
    adjudicated = len(sys.argv) > 3
    if adjudicated:
        adj = pd.read_excel(sys.argv[3], sheet_name="Adjudicate")
        fin = dict(zip(adj["Item"], adj["Final label"].astype(str).str.strip().str.lower()))
        df["final"] = [x if x == y else fin.get(i) for i, x, y in zip(df.item_no, df.A, df.B)]
        if df.final.isna().any() or not df.final.isin(LABELS).all():
            sys.exit("Adjudication file does not give a valid final label for every disagreement.")
        main_sub, main_note = df, f"all {len(df)} items, adjudicated"
    else:
        main_sub, main_note = cons, f"{len(cons)} consensus items"
    hcol = "final" if adjudicated else "human"

    ref = pd.read_csv(BASE / EXPERIMENTS["exp-01b"][0], usecols=["Unnamed: 0", "Sentiment"])
    pos = pd.Series(np.arange(len(ref)), index=ref["Unnamed: 0"])
    pop = ref.Sentiment.value_counts()
    preds = {}
    for name, (f, col) in EXPERIMENTS.items():
        preds[name] = encode(pd.read_csv(BASE / f, usecols=[col])[col])

    def block(sub, human_col):
        idx = pos[sub.review_id].to_numpy()
        w = sub.Sentiment.map(pop / sub.Sentiment.value_counts()).to_numpy(float)
        tr = encode(sub.Sentiment); th = encode(sub[human_col])
        rows = []
        for name, p in preds.items():
            m_r, f_r, acc_r = wscores(tr, p[idx], w); m_h, f_h, acc_h = wscores(th, p[idx], w)
            rows.append((NAMES[name], m_r, f_r[1], acc_r, m_h, f_h[1], acc_h))
        share = {l: float((w * (sub[human_col] == l)).sum() / w.sum()) for l in LABELS}
        match = float((w * (sub[human_col] == sub.Sentiment)).sum() / w.sum())
        return pd.DataFrame(rows, columns=["config", "mf1_rating", "neu_rating", "acc_rating", "mf1_human", "neu_human", "acc_human"]), share, match

    main_tab, share, match = block(main_sub, hcol)
    sens = {f"annotator {n} alone": block(df.dropna(subset=[n]), n)[0] for n in ("A", "B")}
    if adjudicated:
        sens = {f"consensus subset ({len(cons)} items)": block(cons, "human")[0], **sens}
        adj_pat = pd.crosstab(adj["Label 1"] + "/" + adj["Label 2"], adj["Final label"].str.strip().str.lower())

    out = ROOT / "annotation"
    df.to_csv(out / "annotation_labels.csv", index=False)
    ct = pd.crosstab(main_sub.Sentiment, main_sub[hcol]).reindex(index=list(LABELS), columns=list(LABELS), fill_value=0)
    L = ["# Human annotation results (review comment 1)", "",
         f"Items: {len(df)} · labelled by both: {len(pair)} · raw agreement {agree:.3f} · Cohen's kappa {kappa:.3f} · "
         f"consensus items: {len(cons)} · disagreements: {len(pair) - len(cons)}", "",
         "## Annotator A (rows) vs annotator B (columns)", "", pd.crosstab(pair.A, pair.B).to_markdown(), "",
         f"## Rating label (rows) vs human label (columns), {main_note}", "", ct.to_markdown(), "",
         f"Weighted to the full data: rating label matches the human label for {100*match:.1f}% of reviews; "
         "human-label shares " + ", ".join(f"{l} {100*v:.1f}%" for l, v in share.items()) + ".", "",
         f"## Six configurations, {main_note} (weighted)", "",
         "| Config | Macro F1 (rating) | Neutral F1 (rating) | Accuracy (rating) | Macro F1 (human) | Neutral F1 (human) | Accuracy (human) |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for r in main_tab.itertuples():
        L.append(f"| {r.config} | {r.mf1_rating:.4f} | {r.neu_rating:.4f} | {100*r.acc_rating:.1f}% | {r.mf1_human:.4f} | {r.neu_human:.4f} | {100*r.acc_human:.1f}% |")
    for n, t in sens.items():
        L += ["", f"## Sensitivity: {n} (weighted)", "",
              "| Config | Macro F1 (rating) | Macro F1 (human) | Neutral F1 (human) |", "|---|---:|---:|---:|"]
        L += [f"| {r.config} | {r.mf1_rating:.4f} | {r.mf1_human:.4f} | {r.neu_human:.4f} |" for r in t.itertuples()]
    if adjudicated:
        L += ["", "## Adjudication: annotator labels (rows) vs final label (columns)", "", adj_pat.to_markdown()]
    L += ["", f"## Three-star items by Recommended IND ({main_note})", ""]
    for r in (0, 1):
        s = main_sub[(main_sub.Sentiment == "neutral") & (main_sub["Recommended IND"] == r)]
        L.append(f"- Recommended IND = {r}: n = {len(s)}, human labels " + ", ".join(f"{k} {v}" for k, v in s[hcol].value_counts().items()))
    (out / "annotation_results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
