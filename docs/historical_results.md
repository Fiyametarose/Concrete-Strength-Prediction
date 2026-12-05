# Historical Results

The original assignment-era notebook trained Ridge and KNN experiments separately and used an 80/20 split with `random_state=42`. The notebook reported a historical KNN result of MSE 72.42, MAE 6.77, and R2 0.72, and described an earlier grid search near 5 neighbors.

These values are preserved as historical evidence only. They were not reproduced until the corrected pipeline in `src/train.py` and should not be compared directly with newly reproduced metrics without matching splits and preprocessing.
