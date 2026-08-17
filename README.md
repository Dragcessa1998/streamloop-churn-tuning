# StreamLoop — Tuning the Churn Model

The notebook identifies and can load the required official IBM Telco URL directly. The repository also keeps an exact local copy of that source so training remains reproducible when GitHub rate-limits raw downloads. A default Random Forest baseline is compared with a two-stage `RandomizedSearchCV` → `GridSearchCV` process. All preprocessing stays inside the pipeline, and both searches use only the training split.

```bash
uv sync
uv run python -m src.train
uv run pytest -q
```

The final pipeline is saved in `models/`; exact metrics and candidate variance are in `reports/metrics.json` and `tuning_report.md`.
