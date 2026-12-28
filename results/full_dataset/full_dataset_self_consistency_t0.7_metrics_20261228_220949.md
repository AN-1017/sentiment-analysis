# Sentiment Analysis Metrics — Self-Consistency Voting (exp-05)

**Run:** 2026-12-28 23:04:52  
**Input:** `data/full_dataset.csv`  
**Total reviews:** 22641  
**Model:** `gpt-4o-mini` · **Temperature:** `0.7` · **Max tokens:** `1024`

## Design

Five independent LLM calls analyse each review in parallel. Final sentiment
is determined by majority vote (ties broken by `Counter.most_common`).

## Overall Accuracy

`0.7740` (77.40%)

## Classification Report

```
              precision    recall  f1-score   support

        good       0.99      0.81      0.89     17448
     neutral       0.29      0.44      0.35      2823
        poor       0.52      0.87      0.65      2370

    accuracy                           0.77     22641
   macro avg       0.60      0.71      0.63     22641
weighted avg       0.85      0.77      0.80     22641
```

## Confusion Matrix

| True \ Predicted | good | neutral | poor |
|:---|---:|---:|---:|
| **good** | 14207 | 2790 | 451 |
| **neutral** | 102 | 1254 | 1467 |
| **poor** | 15 | 292 | 2063 |

## Predicted Sentiment Distribution

| Sentiment | Count | % |
|:---|---:|---:|
| good | 14324 | 63.3% |
| neutral | 4336 | 19.2% |
| poor | 3981 | 17.6% |

## True Sentiment Distribution

| Sentiment | Count | % |
|:---|---:|---:|
| good | 17448 | 77.1% |
| neutral | 2823 | 12.5% |
| poor | 2370 | 10.5% |

## Voting Stats

| Vote pattern | Count | % |
|:---|---:|---:|
| Majority vote (5 LLMs): good=5 → good | 14079 | 62.2% |
| Majority vote (5 LLMs): neutral=5 → neutral | 3830 | 16.9% |
| Majority vote (5 LLMs): poor=5 → poor | 3715 | 16.4% |
| Majority vote (5 LLMs): neutral=4, poor=1 → neutral | 159 | 0.7% |
| Majority vote (5 LLMs): poor=4, neutral=1 → poor | 158 | 0.7% |
| Majority vote (5 LLMs): good=4, neutral=1 → good | 145 | 0.6% |
| Majority vote (5 LLMs): neutral=4, good=1 → neutral | 141 | 0.6% |
| Majority vote (5 LLMs): neutral=3, poor=2 → neutral | 108 | 0.5% |
| Majority vote (5 LLMs): poor=3, neutral=2 → poor | 107 | 0.5% |
| Majority vote (5 LLMs): good=3, neutral=2 → good | 99 | 0.4% |
| Majority vote (5 LLMs): neutral=3, good=2 → neutral | 97 | 0.4% |
| Majority vote (5 LLMs): neutral=2, poor=2, good=1 → neutral | 1 | 0.0% |
| Majority vote (5 LLMs): poor=3, good=2 → poor | 1 | 0.0% |
| Majority vote (5 LLMs): good=4, poor=1 → good | 1 | 0.0% |