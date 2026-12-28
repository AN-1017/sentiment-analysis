# Self-consistency voting at temperature 0.7 (review comment 5)

Results file: `full_dataset_self_consistency_t0.7_results_20261228_220949.csv` · Reviews: 22,641 · Bootstrap 10,000, permutations 10,000, seed 0

## Performance

| Configuration | Temp. | Calls | Macro F1 | Pos. F1 | Neu. F1 | Neg. F1 | Accuracy | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp-01b: single call | 0 | 1 | 0.6301 | 0.8937 | 0.3475 | 0.6492 | 77.28% | 0 |
| Exp-05: majority of 5 | 0 | 5 | 0.6295 | 0.8941 | 0.3465 | 0.6481 | 77.32% | 0 |
| Single call (vote 1) | 0.7 | 1 | 0.6301 | 0.8938 | 0.3477 | 0.6487 | 77.29% | 0 |
| Exp-05: majority of 5 | 0.7 | 5 | 0.6314 | 0.8943 | 0.3503 | 0.6497 | 77.40% | 0 |

Macro F1 of each of the five single calls at T=0.7: 0.6301, 0.6289, 0.6301, 0.6308, 0.6318 (mean 0.6303, range 0.6289–0.6318).

## Vote diversity

| Vote split | T=0 (original) | T=0.7 |
|---|---:|---:|
| 5 | 22,335 (98.6%) | 21,624 (95.5%) |
| 4-1 | 168 (0.7%) | 604 (2.7%) |
| 3-2 | 138 (0.6%) | 412 (1.8%) |
| 2-2-1 | 0 (0.0%) | 1 (0.0%) |

2-2-1 splits are ties, broken by `Counter.most_common` (the label voted first).

## Vote 1 → majority at T=0.7

Majority corrected 124 of vote 1's errors and introduced 100; net +24 correct.

## Pre-specified comparisons (Holm over C1–C3)

| ID | Comparison (A vs B) | Macro F1 A | Macro F1 B | Δ (B−A) | 95% CI | p (2-sided) | Holm p |
|---|---|---:|---:|---:|---|---:|---:|
| C1 (primary) | Single call at T=0.7 vs majority of 5 at T=0.7 | 0.6301 | 0.6314 | +0.0014 | [-0.0007, +0.0035] | 0.2009 | 0.4018 |
| C2 | Exp-01b (T=0) vs majority of 5 at T=0.7 | 0.6301 | 0.6314 | +0.0013 | [-0.0008, +0.0034] | 0.2165 | 0.4018 |
| C3 | Exp-05 (T=0) vs majority of 5 at T=0.7 | 0.6295 | 0.6314 | +0.0019 | [-0.0002, +0.0040] | 0.0753 | 0.2259 |

Lack of statistical significance is not proof of equivalence.
