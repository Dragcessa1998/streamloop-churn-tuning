from pathlib import Path

import pandas as pd

from src.train import build_pipeline, load_data, split_before_modeling


def synthetic_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "customerID": [f"C-{index}" for index in range(20)],
        "tenure": list(range(1, 21)),
        "MonthlyCharges": [20 + index * 3 for index in range(20)],
        "TotalCharges": [str((20 + index * 3) * (index + 1)) for index in range(20)],
        "Contract": ["Month-to-month", "Two year"] * 10,
        "Churn": ["Yes", "No"] * 10,
    })


def test_cleaning_and_split_keep_holdout_disjoint(tmp_path: Path) -> None:
    source = tmp_path / "streamloop.csv"
    synthetic_frame().to_csv(source, index=False)
    features, target = load_data(str(source))
    train_x, test_x, train_y, test_y = split_before_modeling(features, target)
    assert set(train_x.index).isdisjoint(test_x.index)
    assert len(train_y) == 16
    assert len(test_y) == 4


def test_preprocessing_lives_inside_pipeline(tmp_path: Path) -> None:
    source = tmp_path / "streamloop.csv"
    synthetic_frame().to_csv(source, index=False)
    features, target = load_data(str(source))
    pipeline = build_pipeline(features)
    assert list(pipeline.named_steps) == ["preprocess", "classifier"]
    pipeline.fit(features, target)
    assert len(pipeline.predict(features.head(3))) == 3
