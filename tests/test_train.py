import json
import tempfile
from pathlib import Path

import pandas as pd

from src.train import FEATURE_NAMES, TARGET_NAME, train


def test_training_outputs(tmp_path):
    values = {
        name: [float(i + 1) for i in range(40)]
        for name in FEATURE_NAMES
    }
    values[TARGET_NAME] = [float(i * 0.5) for i in range(40)]
    data_path = tmp_path / "data.csv"
    pd.DataFrame(values).to_csv(data_path, index=False)
    output = tmp_path / "results"

    metrics = train(data_path, output)

    assert metrics["n_rows"] == 40
    assert (output / "best_model.joblib").exists()
    assert (output / "metrics.json").exists()
    assert (output / "actual_vs_predicted.png").exists()
    assert (output / "residual_analysis.png").exists()
