"""Build one labelling workbook per annotator from annotation_items.csv.
Usage: python make_annotation_sheets.py <repo_root>"""
import sys, pathlib
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import FormulaRule

root = pathlib.Path(sys.argv[1]); out = root / "annotation"
items = pd.read_csv(out / "annotation_items.csv")
N = len(items); last = N + 1
F = "Arial"
hdr_fill = PatternFill("solid", fgColor="1F3864"); in_fill = PatternFill("solid", fgColor="FFF2CC")
thin = Side(style="thin", color="BFBFBF")

GUIDE = [
 ("How to label", None),
 ("1", "Read the review text and decide what overall opinion of the product the writer expresses."),
 ("2", "Choose one label in column D: good, neutral or poor."),
 ("3", "good = overall positive: satisfied, likes it, would keep or recommend it, even with minor complaints."),
 ("4", "poor = overall negative: dissatisfied, returning it, would not recommend it, even with some praise."),
 ("5", "neutral = no clear overall lean: genuinely balanced praise and criticism, or mostly factual with little opinion."),
 ("6", "Mixed review that leans one way: use the lean (good or poor), not neutral."),
 ("7", "Judge the text only. Do not guess the star rating, and do not look up the review."),
 ("8", "If you really cannot decide, still pick the closest label, then put Y in column E (Unsure)."),
 ("9", "Work alone. Do not discuss items with the other annotator until both sheets are finished."),
 ("", None),
 ("Cells to edit", None),
 ("", "Only the yellow cells on the Labels sheet: column D (Label, dropdown), E (Unsure, Y or blank) and F (Notes, optional)."),
 ("", None),
 ("Example row (format only, not one of your items)", None),
]

def build(name):
    wb = Workbook()
    g = wb.active; g.title = "Instructions"
    g.column_dimensions["A"].width = 14; g.column_dimensions["B"].width = 105
    g["A1"] = "Human annotation: sentiment of clothing reviews"; g["A1"].font = Font(name=F, size=14, bold=True)
    g["A2"] = f"Annotator: {name}"; g["A2"].font = Font(name=F, size=11, italic=True)
    r = 4
    for a, b in GUIDE:
        if b is None:
            g.cell(r, 1, a).font = Font(name=F, bold=True, size=11)
        else:
            g.cell(r, 1, a).font = Font(name=F, size=10)
            c = g.cell(r, 2, b); c.font = Font(name=F, size=10); c.alignment = Alignment(wrap_text=True, vertical="top")
        r += 1
    ex = ["Item", "Review ID", "Review text", "Label", "Unsure", "Notes"]
    exv = [0, 0, "Love the colour and it fits well, but the zip feels a bit cheap.", "good", "", "Minor complaint, clearly positive overall"]
    for j, (h, v) in enumerate(zip(ex, exv)):
        g.cell(r, 1, f"{h}:").font = Font(name=F, size=10, bold=True)
        g.cell(r, 2, v).font = Font(name=F, size=10, italic=True); r += 1
    r += 1
    g.cell(r, 1, "Progress").font = Font(name=F, bold=True, size=11)
    g.cell(r, 2, f'=COUNTA(Labels!D2:D{last})&" of {N} labelled"').font = Font(name=F, size=10)

    s = wb.create_sheet("Labels")
    heads = ["Item", "Review ID", "Review text", "Label", "Unsure (Y)", "Notes"]
    widths = [7, 11, 90, 12, 11, 30]
    for j, (h, w) in enumerate(zip(heads, widths), 1):
        c = s.cell(1, j, h); c.font = Font(name=F, bold=True, color="FFFFFF"); c.fill = hdr_fill
        c.alignment = Alignment(horizontal="center", vertical="center")
        s.column_dimensions[c.column_letter].width = w
    for i, row in enumerate(items.itertuples(index=False), 2):
        vals = [row.item_no, row.review_id, row.Review_text, None, None, None]
        for j, v in enumerate(vals, 1):
            c = s.cell(i, j, v); c.font = Font(name=F, size=10)
            c.alignment = Alignment(wrap_text=(j in (3, 6)), vertical="top", horizontal="center" if j in (1, 2, 4, 5) else None)
            c.border = Border(bottom=thin)
            if j >= 4: c.fill = in_fill
    dv = DataValidation(type="list", formula1='"good,neutral,poor"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Invalid label", error="Choose good, neutral or poor.")
    dv.add(f"D2:D{last}"); s.add_data_validation(dv)
    dv2 = DataValidation(type="list", formula1='"Y"', allow_blank=True); dv2.add(f"E2:E{last}"); s.add_data_validation(dv2)
    s.conditional_formatting.add(f"D2:D{last}", FormulaRule(formula=[f'LEN(D2)>0'], fill=PatternFill("solid", fgColor="E2EFDA")))
    s.freeze_panes = "D2"; s.auto_filter.ref = f"A1:F{last}"
    wb.active = 1
    p = out / f"annotator_{name}.xlsx"; wb.save(p); return p

for n in ("A", "B"): print(build(n))
