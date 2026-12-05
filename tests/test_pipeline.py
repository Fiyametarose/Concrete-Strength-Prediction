from pathlib import Path

import pandas as pd

from src.train import FEATURE_NAMES, TARGET_NAME, load_data, train


def test_dataset_loader(tmp_path):
    frame = {
        **{name: [1.0] for name in FEATURE_NAMES},
        TARGET_NAME: [1.0],
    }
    path = tmp_path / "data.csv"
    pd.DataFrame(frame).to_csv(path, index=False)
    X, y = load_data(path)
    assert len(X) == 1
    assert len(y) == 1
