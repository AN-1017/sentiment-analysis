"""Build the adjudication workbook: every review the two annotators labelled
differently, plus reviews only one annotator labelled. The adjudicator sees the
text and both labels, never the rating, Recommended IND or model predictions.
Usage: python make_adjudication_sheet.py <repo_root>   (reads annotation/annotation_labels.csv)"""
import sys, pathlib
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import FormulaRule

root = pathlib.Path(sys.argv[1]); out = root / "annotation"
lab = pd.read_csv(out / "annotation_labels.csv")
items = pd.read_csv(out / "annotation_items.csv")
d = lab.merge(items[["item_no", "Review_text"]], on="item_no")
todo = d[(d.A != d.B) | d.A.isna() | d.B.isna()].copy()
todo["Label 1"] = todo.A.fillna("(not labelled)"); todo["Label 2"] = todo.B.fillna("(not labelled)")
N = len(todo); last = N + 1
F = "Arial"; hdr = PatternFill("solid", fgColor="1F3864"); inp = PatternFill("solid", fgColor="FFF2CC"); thin = Side(style="thin", color="BFBFBF")

wb = Workbook(); g = wb.active; g.title = "Instructions"
g.column_dimensions["A"].width = 14; g.column_dimensions["B"].width = 105
rows = [("Adjudication: final labels for disputed reviews", None, 14),
        ("", None, 10),
        ("What this is", None, 11),
        ("", f"The two annotators labelled these {N} reviews differently, or only one of them labelled the review. Choose the final label.", 10),
        ("", "Label 1 and Label 2 are the two annotators' labels. You may choose either, or the third label if both seem wrong.", 10),
        ("", None, 10),
        ("Guidelines", None, 11),
        ("good", "Overall positive: satisfied, likes it, would keep or recommend it, even with minor complaints.", 10),
        ("poor", "Overall negative: dissatisfied, returning it, would not recommend it, even with some praise.", 10),
        ("neutral", "No clear overall lean: genuinely balanced praise and criticism, or mostly factual with little opinion.", 10),
        ("mixed", "A mixed review that leans one way gets the lean (good or poor), not neutral.", 10),
        ("text only", "Judge the review text only. Do not guess the star rating or look the review up.", 10),
        ("", None, 10),
        ("Cells to edit", "Only the yellow cells on the Adjudicate sheet: column F (Final label, dropdown) and G (Notes, optional).", 10),
        ("Example", "Text: \"Love the colour but the zip broke after one wear, sending it back.\"  Label 1: neutral  Label 2: poor  ->  Final: poor", 10),
        ("", None, 10),
        ("Progress", f'=COUNTA(Adjudicate!F2:F{last})&" of {N} decided"', 10)]
for i, (a, b, sz) in enumerate(rows, 1):
    g.cell(i, 1, a).font = Font(name=F, size=sz, bold=(b is None or sz > 10 or a in ("Cells to edit", "Example", "Progress")))
    if b is not None:
        c = g.cell(i, 2, b); c.font = Font(name=F, size=10); c.alignment = Alignment(wrap_text=True, vertical="top")
s = wb.create_sheet("Adjudicate")
heads = ["Item", "Review ID", "Review text", "Label 1", "Label 2", "Final label", "Notes"]
for j, (h, w) in enumerate(zip(heads, [7, 11, 85, 14, 14, 13, 30]), 1):
    c = s.cell(1, j, h); c.font = Font(name=F, bold=True, color="FFFFFF"); c.fill = hdr
    c.alignment = Alignment(horizontal="center", vertical="center"); s.column_dimensions[c.column_letter].width = w
for i, (_, r) in enumerate(todo.iterrows(), 2):
    vals = [r.item_no, r.review_id, r.Review_text, r["Label 1"], r["Label 2"], None, None]
    for j, v in enumerate(vals, 1):
        c = s.cell(i, j, v); c.font = Font(name=F, size=10); c.border = Border(bottom=thin)
        c.alignment = Alignment(wrap_text=j in (3, 7), vertical="top", horizontal="center" if j in (1, 2, 4, 5, 6) else None)
        if j >= 6: c.fill = inp
dv = DataValidation(type="list", formula1='"good,neutral,poor"', allow_blank=True, showErrorMessage=True,
                    errorTitle="Invalid label", error="Choose good, neutral or poor."); dv.add(f"F2:F{last}"); s.add_data_validation(dv)
s.conditional_formatting.add(f"F2:F{last}", FormulaRule(formula=["LEN(F2)>0"], fill=PatternFill("solid", fgColor="E2EFDA")))
s.freeze_panes = "D2"; wb.active = 1
p = out / "adjudication.xlsx"; wb.save(p); print(p, N, "rows")
