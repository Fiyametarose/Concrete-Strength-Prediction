import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_NAMES = [
    "Cement",
    "Blast Furnace Slag",
    "Fly Ash",
    "Water",
    "Superplasticizer",
    "Coarse Aggregate",
    "Fine Aggregate",
    "Age",
]
TARGET_NAME = "Concrete compressive strength"


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(path)
    missing = set(FEATURE_NAMES + [TARGET_NAME]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame.isna().sum().sum():
        raise ValueError("Dataset contains missing values")
    return frame[FEATURE_NAMES], frame[TARGET_NAME]


def train(data_path: Path, output_dir: Path) -> dict:
    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    ridge = Pipeline([
        ("scale", StandardScaler()),
        ("model", Ridge()),
    ])
    ridge_search = GridSearchCV(
        ridge,
        {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
    )
    ridge_search.fit(X_train, y_train)

    knn = Pipeline([
        ("scale", StandardScaler()),
        ("model", KNeighborsRegressor()),
    ])
    knn_search = GridSearchCV(
        knn,
        {
            "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 29],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        },
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
    )
    knn_search.fit(X_train, y_train)

    searches = {
        "ridge": ridge_search,
        "knn": knn_search,
    }
    best_name = max(
        searches,
        key=lambda name: searches[name].best_score_,
    )
    model = searches[best_name].best_estimator_
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "dataset": "UCI Concrete Compressive Strength",
        "n_rows": int(len(X)),
        "test_size": 0.20,
        "random_seed": 42,
        "ridge": {
            "best_params": ridge_search.best_params_,
            "cv_rmse": float(-ridge_search.best_score_),
        },
        "knn": {
            "best_params": knn_search.best_params_,
            "cv_rmse": float(-knn_search.best_score_),
        },
        "selected_model": best_name,
        "test": {
            "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
            "mae": float(mean_absolute_error(y_test, predictions)),
            "r2": float(r2_score(y_test, predictions)),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    joblib.dump(model, output_dir / "best_model.joblib")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, predictions, alpha=0.65)
    bounds = [
        min(y_test.min(), predictions.min()),
        max(y_test.max(), predictions.max()),
    ]
    ax.plot(bounds, bounds, "r--", label="Ideal prediction")
    ax.set(xlabel="Actual strength (MPa)", ylabel="Predicted strength (MPa)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    residuals = y_test - predictions
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(predictions, residuals, alpha=0.65)
    axes[0].axhline(0, color="r", linestyle="--")
    axes[0].set(xlabel="Predicted strength (MPa)", ylabel="Residual (MPa)")
    sns.histplot(residuals, kde=True, ax=axes[1])
    axes[1].set(xlabel="Residual (MPa)")
    fig.tight_layout()
    fig.savefig(output_dir / "residual_analysis.png", dpi=150)
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/raw/Concrete-Data.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
    )
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.output), indent=2))
