"""Shared helpers: the competition metric and Kaggle submission files."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Target weights of the competition metric (see the Kaggle Evaluation page).
TARGET_WEIGHTS = pd.Series({
    "Dry_Green_g": 0.1,
    "Dry_Dead_g": 0.1,
    "Dry_Clover_g": 0.1,
    "GDM_g": 0.2,
    "Dry_Total_g": 0.5,
})


def kaggle_r2(actual: pd.DataFrame, predicted: pd.DataFrame) -> float:
    """Weighted R² computed over all (image, target) values together.

    Every value is weighted by its target's weight. The baseline in the
    denominator is the single weighted mean of all values, not a per-target mean.
    """
    predicted = predicted.loc[actual.index, actual.columns]
    weights = TARGET_WEIGHTS[actual.columns]

    weighted_mean = (actual * weights).sum().sum() / (weights.sum() * len(actual))
    residual = ((actual - predicted) ** 2 * weights).sum().sum()
    total = ((actual - weighted_mean) ** 2 * weights).sum().sum()
    return float(1 - residual / total)

def target_errors(actual: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """RMSE, MAE (both in grams) and plain R² of every target, one row per target.

    Unlike `kaggle_r2`, each target is scored on its own and against its own mean,
    so the table shows which targets a model predicts well.
    """
    predicted = predicted.loc[actual.index, actual.columns]
    error = actual - predicted
    residual = (error ** 2).sum()
    total = ((actual - actual.mean()) ** 2).sum()
    return pd.DataFrame({
        "RMSE (g)": (error ** 2).mean() ** 0.5,
        "MAE (g)": error.abs().mean(),
        "R²": 1 - residual / total,
    })

def make_submission(test: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Turn wide predictions into the long format Kaggle expects.

    `test` is test.csv: one row per (image, target) pair with the columns
    sample_id, image_path and target_name.
    `predictions` has one row per image (index = image_path) and one column per target.
    Returns a table with the columns sample_id and target, in the order of test.csv.
    """
    long = predictions.rename_axis("image_path").reset_index().melt(
        id_vars="image_path", var_name="target_name", value_name="target")
    submission = test.merge(long, on=["image_path", "target_name"], how="left")

    if submission["target"].isna().any():
        missing = submission.loc[submission["target"].isna(), "sample_id"].tolist()
        raise ValueError(f"No prediction for {len(missing)} rows, e.g. {missing[:3]}")
    # A weight cannot be negative.
    submission["target"] = submission["target"].clip(lower=0)
    return submission[["sample_id", "target"]]


def save_submission(submission: pd.DataFrame, path="submission.csv") -> Path:
    """Write the submission without the index column and return its path."""
    path = Path(path)
    submission.to_csv(path, index=False)
    return path




def plot_predictions(actual: pd.DataFrame, predicted: pd.DataFrame,
                     target: str = "Dry_Total_g", title: str = "", axis=None):
    """Scatter plot of predicted against actual grams for one target.

    Points on the diagonal are perfect. Points below it were predicted too low.
    """
    if axis is None:
        _, axis = plt.subplots(figsize=(5, 5))
    x = actual[target]
    y = predicted.loc[actual.index, target]

    limit = max(x.max(), y.max()) * 1.05  # same range on both axes
    axis.scatter(x, y, s=14, alpha=0.6)
    axis.plot([0, limit], [0, limit], color="black", linewidth=1, label="Perfect prediction")
    axis.set_xlim(0, limit)
    axis.set_ylim(0, limit)
    axis.set_aspect("equal")
    axis.set_xlabel(f"Actual {target} (grams)")
    axis.set_ylabel(f"Predicted {target} (grams)")
    axis.set_title(title)
    axis.legend(loc="upper left")
    axis.grid(alpha=0.3)
    return axis


def plot_residuals(actual: pd.DataFrame, predicted: pd.DataFrame,
                   target: str = "Dry_Total_g", title: str = "", axis=None):
    """Scatter plot of the residuals (actual - predicted) against the predictions.

    A good model leaves a shapeless cloud around zero. Points above the line were
    predicted too low, points below it too high.
    """
    if axis is None:
        _, axis = plt.subplots(figsize=(6, 4))
    fitted = predicted.loc[actual.index, target]
    residual = actual[target] - fitted

    axis.scatter(fitted, residual, s=14, alpha=0.6)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xlabel(f"Predicted {target} (grams)")
    axis.set_ylabel("Residual: actual - predicted (grams)")
    axis.set_title(title)
    axis.grid(alpha=0.3)
    return axis