# StreamLoop Churn Model — Tuning Report

## Decision metric

The search optimizes **recall for churners**. Missing a customer who will churn
loses recurring subscription revenue, while contacting a non-churner mainly costs
one retention offer. Accuracy would hide missed churners behind the larger `No`
class, so it is not the decision metric.

## Baseline versus tuned holdout

The untouched test set was evaluated once for the default baseline and once for
the final tuned model.

| Model | Recall | Precision | F1 | ROC AUC |
|---|---:|---:|---:|---:|
| Default Random Forest | 0.4759 | 0.6117 | 0.5353 | 0.8160 |
| Tuned Random Forest | 0.8155 | 0.4685 | 0.5951 | 0.8302 |

## Search process and stability

`RandomizedSearchCV` first explored a broad space on the training split only.
`GridSearchCV` then refined the region around the random-search winner. Both used
five stratified folds, `scoring="recall"`, `n_jobs=-1`, and automatic `refit=True`.
The selected grid candidate reached **0.8308 ± 0.0253**
recall across folds. The top candidates and their fold variation are preserved in
`metrics.json`; the winner combines the highest mean with an explicitly reported
stability band instead of relying on a single score.

## Final hyperparameters

```json
{
  "classifier__class_weight": {
    "0": 1,
    "1": 3
  },
  "classifier__max_depth": 3,
  "classifier__max_features": "log2",
  "classifier__min_samples_leaf": 5,
  "classifier__n_estimators": 103
}
```

Preprocessing remains inside the fitted pipeline, so imputation, scaling, and
one-hot encoding learn exclusively from each training fold. The held-out test set
never participates in either search.
