# Human annotation (ICSCA 2027 revision, review comment 1)

Validation subset for the rating-derived labels. Main results stay on the full 22,641 reviews.

## Sample
- 300 reviews drawn with `scripts/draw_annotation_sample.py` (seed 0) from the Exp-01b results file.
- Stratified by rating-derived label: 150 neutral, 75 good, 75 poor; order shuffled.
- Annotators see review text only (the same `Review_text` the models received): no rating, Recommended IND or predictions.

## Files
| File | Who sees it |
|---|---|
| `annotator_A.xlsx`, `annotator_B.xlsx` | One per annotator. Label column D, flag column E. |
| `annotation_items.csv` | Text-only items (source of the workbooks). |
| `annotation_key.csv` | Rating label, rating, Recommended IND. **Do not open until both annotators finish.** |

## Protocol
1. Agree the guidelines (Instructions sheet) before anyone starts; do not change them mid-way.
2. Annotators A and B label independently and do not discuss items.
3. Compute Cohen's kappa on the independent labels.
4. A third team member resolves disagreements to give the final label; keep both original labels.
5. Compare final labels with rating labels and rescore all six configurations on the subset.
   Per-class figures can be reported directly; any overall figure must be reweighted to the
   full-data class mix (good 77.1%, neutral 12.5%, poor 10.5%) because neutral is oversampled.
