# Human annotation results (review comment 1)

Items: 300 · labelled by both: 300 · raw agreement 0.830 · Cohen's kappa 0.690 · consensus items: 249 · disagreements: 51

## Annotator A (rows) vs annotator B (columns)

| A       |   good |   neutral |   poor |
|:--------|-------:|----------:|-------:|
| good    |     62 |         8 |      2 |
| neutral |      8 |        21 |     24 |
| poor    |      3 |         6 |    166 |

## Rating label (rows) vs human label (columns), all 300 items, adjudicated

| Sentiment   |   good |   neutral |   poor |
|:------------|-------:|----------:|-------:|
| good        |     67 |         5 |      3 |
| neutral     |     12 |        35 |    103 |
| poor        |      0 |         3 |     72 |

Weighted to the full data: rating label matches the human label for 81.8% of reviews; human-label shares good 69.8%, neutral 8.5%, poor 21.7%.

## Six configurations, all 300 items, adjudicated (weighted)

| Config | Macro F1 (rating) | Neutral F1 (rating) | Accuracy (rating) | Macro F1 (human) | Neutral F1 (human) | Accuracy (human) |
|---|---:|---:|---:|---:|---:|---:|
| Exp-01 | 0.5970 | 0.2668 | 76.0% | 0.8166 | 0.5915 | 89.4% |
| Exp-01b | 0.6135 | 0.3045 | 76.7% | 0.8187 | 0.6018 | 89.4% |
| Exp-02 | 0.6183 | 0.3106 | 76.9% | 0.8196 | 0.6030 | 89.5% |
| Exp-03 | 0.6105 | 0.2919 | 76.6% | 0.8181 | 0.5980 | 89.5% |
| Exp-04 | 0.6096 | 0.2953 | 76.5% | 0.8149 | 0.5930 | 89.3% |
| Exp-05 | 0.6100 | 0.2919 | 76.6% | 0.8151 | 0.5916 | 89.3% |

## Sensitivity: consensus subset (249 items) (weighted)

| Config | Macro F1 (rating) | Macro F1 (human) | Neutral F1 (human) |
|---|---:|---:|---:|
| Exp-01 | 0.6143 | 0.8418 | 0.6136 |
| Exp-01b | 0.6304 | 0.8486 | 0.6354 |
| Exp-02 | 0.6368 | 0.8497 | 0.6376 |
| Exp-03 | 0.6305 | 0.8485 | 0.6321 |
| Exp-04 | 0.6275 | 0.8450 | 0.6252 |
| Exp-05 | 0.6305 | 0.8485 | 0.6321 |

## Sensitivity: annotator A alone (weighted)

| Config | Macro F1 (rating) | Macro F1 (human) | Neutral F1 (human) |
|---|---:|---:|---:|
| Exp-01 | 0.5970 | 0.8145 | 0.6383 |
| Exp-01b | 0.6135 | 0.8184 | 0.6503 |
| Exp-02 | 0.6183 | 0.8192 | 0.6514 |
| Exp-03 | 0.6105 | 0.8183 | 0.6479 |
| Exp-04 | 0.6096 | 0.8154 | 0.6437 |
| Exp-05 | 0.6100 | 0.8158 | 0.6430 |

## Sensitivity: annotator B alone (weighted)

| Config | Macro F1 (rating) | Macro F1 (human) | Neutral F1 (human) |
|---|---:|---:|---:|
| Exp-01 | 0.5970 | 0.7209 | 0.4021 |
| Exp-01b | 0.6135 | 0.7245 | 0.4175 |
| Exp-02 | 0.6183 | 0.7253 | 0.4184 |
| Exp-03 | 0.6105 | 0.7238 | 0.4108 |
| Exp-04 | 0.6096 | 0.7238 | 0.4137 |
| Exp-05 | 0.6100 | 0.7269 | 0.4173 |

## Adjudication: annotator labels (rows) vs final label (columns)

| row_0        |   good |   neutral |   poor |
|:-------------|-------:|----------:|-------:|
| good/neutral |      7 |         1 |      0 |
| good/poor    |      1 |         0 |      1 |
| neutral/good |      8 |         0 |      0 |
| neutral/poor |      0 |        18 |      6 |
| poor/good    |      1 |         0 |      2 |
| poor/neutral |      0 |         3 |      3 |

## Three-star items by Recommended IND (all 300 items, adjudicated)

- Recommended IND = 0: n = 98, human labels poor 80, neutral 14, good 4
- Recommended IND = 1: n = 52, human labels poor 23, neutral 21, good 8
