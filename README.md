# Concrete Strength Prediction

A reproducible regression study comparing Ridge and KNN regression for predicting concrete compressive strength. The implementation uses a single held-out test set and 5-fold shuffled cross-validation on the training set for hyperparameter selection.

## Dataset

- Source: [UCI Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
- Citation: Yeh, I-C. (1998). Concrete compressive strength. UCI Machine Learning Repository. DOI: 10.24432/C5PK67.
- 1,030 observations, 8 numeric inputs, 1 numeric target.
- License: Creative Commons Attribution 4.0 International (CC BY 4.0).
- The original 80/20 historical experiment is preserved separately in `docs/historical_results.md`.

## Run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train.py --data data/raw/Concrete-Data.csv --output results
pytest -q
```

`results/best_model.joblib` packages the fitted preprocessing and estimator together. The script reports RMSE, MAE, and R2 on the held-out test set.

## Development provenance

This repository was initialized from the reviewed source at original commit u{0060}4a7a5c9977684e8637c8a4d5be6c24040e843b88u{0060}. The original history records GitHub Copilot assistance. Dataset attribution and experiment evidence are preserved.
