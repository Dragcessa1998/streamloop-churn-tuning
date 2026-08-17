"""Tune StreamLoop churn prediction without leaking the test set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
RANDOM_STATE = 42
TARGET = "Churn"


def load_data(source: str = DATA_URL) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(source)
    if TARGET not in frame or "TotalCharges" not in frame:
        raise ValueError("The StreamLoop dataset must include Churn and TotalCharges.")
    frame = frame.copy()
    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")
    target = frame.pop(TARGET).map({"No": 0, "Yes": 1})
    if target.isna().any():
        raise ValueError("Churn contains values other than Yes/No.")
    features = frame.drop(columns=["customerID"], errors="ignore")
    return features, target.astype(int)


def split_before_modeling(
    features: pd.DataFrame, target: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=RANDOM_STATE,
    )


def build_pipeline(features: pd.DataFrame) -> Pipeline:
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([
        ("preprocess", preprocessing),
        ("classifier", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ])


def score_model(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> dict[str, float]:
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    precision, recall, f1, _support = precision_recall_fscore_support(
        target, predictions, average="binary", zero_division=0
    )
    return {
        "recall": float(recall),
        "precision": float(precision),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(target, probabilities)),
    }


def top_candidates(search: GridSearchCV, limit: int = 5) -> list[dict[str, Any]]:
    results = pd.DataFrame(search.cv_results_).sort_values(
        ["mean_test_score", "std_test_score"], ascending=[False, True]
    )
    return [
        {
            "rank": int(row["rank_test_score"]),
            "mean_recall": float(row["mean_test_score"]),
            "std_recall": float(row["std_test_score"]),
            "params": row["params"],
        }
        for _, row in results.head(limit).iterrows()
    ]


def _grid_around(params: dict[str, Any]) -> dict[str, list[Any]]:
    trees = int(params["classifier__n_estimators"])
    depth = params["classifier__max_depth"]
    leaf = int(params["classifier__min_samples_leaf"])
    return {
        "classifier__n_estimators": sorted({max(100, trees - 100), trees, trees + 100}),
        "classifier__max_depth": [depth] if depth is None else sorted({max(3, depth - 2), depth, depth + 2}),
        "classifier__min_samples_leaf": sorted({max(1, leaf - 1), leaf, leaf + 1}),
        "classifier__max_features": [params["classifier__max_features"]],
        "classifier__class_weight": [params["classifier__class_weight"]],
    }


def write_report(results: dict[str, Any], destination: Path) -> None:
    baseline = results["baseline_test"]
    tuned = results["tuned_test"]
    best = results["grid_search"]["top_candidates"][0]
    report = f"""# StreamLoop Churn Model — Tuning Report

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
| Default Random Forest | {baseline['recall']:.4f} | {baseline['precision']:.4f} | {baseline['f1']:.4f} | {baseline['roc_auc']:.4f} |
| Tuned Random Forest | {tuned['recall']:.4f} | {tuned['precision']:.4f} | {tuned['f1']:.4f} | {tuned['roc_auc']:.4f} |

## Search process and stability

`RandomizedSearchCV` first explored a broad space on the training split only.
`GridSearchCV` then refined the region around the random-search winner. Both used
five stratified folds, `scoring="recall"`, `n_jobs=-1`, and automatic `refit=True`.
The selected grid candidate reached **{best['mean_recall']:.4f} ± {best['std_recall']:.4f}**
recall across folds. The top candidates and their fold variation are preserved in
`metrics.json`; the winner combines the highest mean with an explicitly reported
stability band instead of relying on a single score.

## Final hyperparameters

```json
{json.dumps(results['grid_search']['best_params'], indent=2)}
```

Preprocessing remains inside the fitted pipeline, so imputation, scaling, and
one-hot encoding learn exclusively from each training fold. The held-out test set
never participates in either search.
"""
    destination.write_text(report, encoding="utf-8")


def train_project(root: Path, source: str | None = None) -> dict[str, Any]:
    source = source or str(root / "data/raw/Telco-Customer-Churn.csv")
    features, target = load_data(source)
    train_x, test_x, train_y, test_y = split_before_modeling(features, target)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    baseline = build_pipeline(train_x)
    baseline.fit(train_x, train_y)
    baseline_test = score_model(baseline, test_x, test_y)

    random_search = RandomizedSearchCV(
        build_pipeline(train_x),
        param_distributions={
            "classifier__n_estimators": randint(150, 551),
            "classifier__max_depth": [None, 5, 8, 12, 16, 22],
            "classifier__min_samples_leaf": randint(1, 9),
            "classifier__max_features": ["sqrt", "log2", 0.5, 0.8],
            "classifier__class_weight": [None, "balanced", {0: 1, 1: 2}, {0: 1, 1: 3}],
        },
        n_iter=20,
        scoring="recall",
        cv=cv,
        n_jobs=-1,
        refit=True,
        random_state=RANDOM_STATE,
        return_train_score=True,
    )
    random_search.fit(train_x, train_y)

    grid_search = GridSearchCV(
        build_pipeline(train_x),
        param_grid=_grid_around(random_search.best_params_),
        scoring="recall",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
    )
    grid_search.fit(train_x, train_y)
    tuned_test = score_model(grid_search.best_estimator_, test_x, test_y)

    results: dict[str, Any] = {
        "dataset_url": DATA_URL,
        "training_source": (
            str(Path(source).relative_to(root))
            if not source.startswith(("http://", "https://")) and Path(source).is_relative_to(root)
            else source
        ),
        "rows": int(len(features)),
        "train_rows": int(len(train_x)),
        "test_rows": int(len(test_x)),
        "target_rate": float(target.mean()),
        "primary_metric": "recall",
        "baseline_test": baseline_test,
        "random_search": {
            "best_cv_recall": float(random_search.best_score_),
            "best_params": random_search.best_params_,
        },
        "grid_search": {
            "best_cv_recall": float(grid_search.best_score_),
            "best_params": grid_search.best_params_,
            "top_candidates": top_candidates(grid_search),
        },
        "tuned_test": tuned_test,
    }

    reports = root / "reports"
    models = root / "models"
    reports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results, root / "tuning_report.md")
    joblib.dump(grid_search.best_estimator_, models / "streamloop_churn_pipeline.joblib")
    return results


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    print(json.dumps(train_project(project_root), indent=2))
