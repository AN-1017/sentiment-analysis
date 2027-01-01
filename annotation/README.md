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
| `annotator_A.xlsx`, `annotator_B.xlsx` (completed) | The two annotators' labels, as returned. |
| `adjudication_completed.xlsx` | The third author's final labels for the 51 disagreements. |
| `annotation_labels.csv` | Both annotators' labels, uncertainty flags and the final label, merged with the key. |
| `annotation_results.md` | Output of `scripts/annotation_analysis.py`: kappa, label comparison, rescoring. |

## Protocol
1. Agree the guidelines (Instructions sheet) before anyone starts; do not change them mid-way.
2. Annotators A and B label independently and do not discuss items.
3. Compute Cohen's kappa on the independent labels.
4. A third author resolved each disagreement (`adjudication.xlsx`, built by
   `scripts/make_adjudication_sheet.py`), seeing the text and both labels but not the rating.
   The final label is the shared label where the annotators agreed, otherwise the adjudicated one.
5. Compare final labels with rating labels and rescore all six configurations on the sample.
   Sensitivity checks: the reviews both annotators agreed on, and each annotator alone.
   Per-class figures can be reported directly; any overall figure must be reweighted to the
   full-data class mix (good 77.1%, neutral 12.5%, poor 10.5%) because neutral is oversampled.

## Results (1 January 2027)
Reproduce with
`python scripts/annotation_analysis.py annotation/annotator_A.xlsx annotation/annotator_B.xlsx annotation/adjudication_completed.xlsx`.
All 300 reviews labelled by both annotators; agreement 83.0%, Cohen's kappa 0.690; 51 disagreements adjudicated.
Of the 150 three-star reviews, the final labels are 103 negative, 35 neutral and 12 positive.
