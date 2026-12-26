![StreamLoop](docs/portfolio/cover.png)

[Español](README.md) · **English**

![Python · pandas · scikit-learn · Jupyter](docs/portfolio/stack.svg)

## How many departing customers can we identify?

StreamLoop compares two Random Forest models on 7,043 [IBM Telco](data/raw/Telco-Customer-Churn.csv) customers. The aim is to identify more customers at risk before offering a retention incentive.

[Notebook](streamloop_churn_tuning.ipynb) · [Report](tuning_report.md) · [Metrics](reports/metrics.json)

## Results on 1,409 held-out customers

| Model | Recall | Precision | F1 | ROC AUC |
|---|---:|---:|---:|---:|
| Baseline | 47.59% | 61.17% | 0.5353 | 0.8160 |
| Tuned | **81.55%** | 46.85% | 0.5951 | 0.8302 |

For every 100 actual departures, the tuned model catches about 82 instead of 48. In return, only about 47 of every 100 alerts correspond to actual departures. Choosing a campaign model requires comparing outreach cost with the cost of losing a customer.

## Reproduce the analysis

The [training script](src/train.py) uses 5,634 records for model selection. RandomizedSearchCV explores combinations and GridSearchCV refines the search using five stratified folds. Imputation, scaling and encoding are fitted inside each fold.

Use Python 3.10+ and uv from the repository root. The last command retrains the model and overwrites the saved model and results.

~~~bash
uv sync --locked
uv run pytest -q
uv run python -m src.train
~~~

The [tests](tests/test_training.py) check split isolation and preprocessing. The local dataset comes from [IBM](https://github.com/IBM/telco-customer-churn-on-icp4d).
