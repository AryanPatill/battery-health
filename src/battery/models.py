"""SOH estimation baselines with leave-one-cell-out evaluation, fixed-window and nested."""

from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from functools import partial

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.battery import config
from src.battery.features import FEATURE_COLUMNS, TEMPERATURE_COLUMN

TARGET = "soh_percent"
Predictor = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def loco_splits(data: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Yield (held_out_cell, train, test); train never contains rows of the held-out cell."""
    for cell in sorted(data["cell"].unique(), key=str):
        is_test = data["cell"] == cell
        yield str(cell), data[~is_test], data[is_test]


def predict_cycle_number_linear(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """'Calendar of use' baseline: SOH as a linear function of cycle number, pooled over train cells."""
    model = LinearRegression().fit(train[["cycle_number"]], train[TARGET])
    return model.predict(test[["cycle_number"]])


def predict_ridge(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    alpha: float = config.RIDGE_ALPHA,
) -> np.ndarray:
    """Ridge on standardised features; imputer and scaler are fitted on the training rows only."""
    # The imputer fills temperature readings flagged as sensor faults (NaN) with the training median.
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=alpha))
    model.fit(train[list(feature_columns)], train[TARGET])
    return model.predict(test[list(feature_columns)])


DEFAULT_PREDICTORS: dict[str, Predictor] = {
    "cycle_number_linear": predict_cycle_number_linear,
    "window_features_ridge": predict_ridge,
    "window_features_temperature_ridge": partial(predict_ridge, feature_columns=[*FEATURE_COLUMNS, TEMPERATURE_COLUMN]),
}


FEATURE_SETS: dict[str, list[str]] = {"window": FEATURE_COLUMNS}
FEATURE_SETS_WITH_TEMPERATURE: dict[str, list[str]] = {
    "window": FEATURE_COLUMNS,
    "window_temperature": [*FEATURE_COLUMNS, TEMPERATURE_COLUMN],
}


def error_metrics(true_soh_percent: np.ndarray, estimated_soh_percent: np.ndarray) -> dict[str, float]:
    """RMSE, MAE and mean signed error (estimate minus truth) in SOH percentage points."""
    error = np.asarray(estimated_soh_percent) - np.asarray(true_soh_percent)
    return {
        "rmse_pp": float(np.sqrt(np.mean(error**2))),
        "mae_pp": float(np.mean(np.abs(error))),
        "bias_pp": float(np.mean(error)),
        "n": int(error.size),
    }


def summarise(predictions: pd.DataFrame, model_names: Sequence[str]) -> dict:
    """Per-cell and pooled metrics for each prediction column."""
    metrics = {}
    for name in model_names:
        per_cell = {
            str(cell): error_metrics(group[TARGET], group[name])
            for cell, group in predictions.groupby("cell", observed=True)
        }
        metrics[name] = {"per_cell": per_cell, "pooled": error_metrics(predictions[TARGET], predictions[name])}
    return metrics


def evaluate_loco(
    data: pd.DataFrame, predictors: Mapping[str, Predictor] = DEFAULT_PREDICTORS
) -> tuple[pd.DataFrame, dict]:
    """Held-out predictions of each predictor and their per-cell and pooled metrics."""
    held_out = []
    for _cell, train, test in loco_splits(data):
        predictions = test[["cell", "cycle_number", TARGET]].copy()
        for name, predict in predictors.items():
            predictions[name] = predict(train, test)
        held_out.append(predictions)
    predictions = pd.concat(held_out, ignore_index=True)
    return predictions, summarise(predictions, list(predictors))


def inner_loco_rmse(train: pd.DataFrame, alpha: float, feature_columns: Sequence[str] = FEATURE_COLUMNS) -> float:
    """Pooled leave-one-cell-out RMSE of ridge within the training cells only."""
    errors = [
        predict_ridge(inner_train, inner_test, feature_columns, alpha) - inner_test[TARGET].to_numpy()
        for _cell, inner_train, inner_test in loco_splits(train)
    ]
    return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))


def select_configuration(
    train_by_key: Mapping[Hashable, pd.DataFrame], feature_sets: Mapping[str, Sequence[str]], alphas: Sequence[float]
) -> tuple[Hashable, str, float, float]:
    """(data key, feature set, alpha, inner RMSE) with the lowest inner leave-one-cell-out RMSE."""
    scores = [
        (inner_loco_rmse(train, alpha, columns), key, name, alpha)
        for key, train in train_by_key.items()
        for name, columns in feature_sets.items()
        for alpha in alphas
    ]
    rmse, key, name, alpha = min(scores)
    return key, name, alpha, rmse


def evaluate_nested_loco(
    data_by_key: Mapping[Hashable, pd.DataFrame],
    feature_sets: Mapping[str, Sequence[str]] = FEATURE_SETS,
    alphas: Sequence[float] = config.RIDGE_ALPHAS,
    column: str = "nested_ridge",
) -> tuple[pd.DataFrame, dict, dict]:
    """Outer leave-one-cell-out; data key (window, smoothing), feature set and alpha chosen per fold
    by inner leave-one-cell-out on the 7 training cells only."""
    any_key = next(iter(data_by_key))
    cells = sorted(data_by_key[any_key]["cell"].unique(), key=str)
    held_out, choices = [], {}
    for cell in cells:
        train_by_key = {k: d[d["cell"] != cell] for k, d in data_by_key.items()}
        key, feature_set, alpha, inner_rmse = select_configuration(train_by_key, feature_sets, alphas)
        test = data_by_key[key][data_by_key[key]["cell"] == cell]
        predictions = test[["cell", "cycle_number", TARGET]].copy()
        predictions[column] = predict_ridge(train_by_key[key], test, feature_sets[feature_set], alpha)
        held_out.append(predictions)
        choices[str(cell)] = {
            "key": list(key) if isinstance(key, tuple) else key,
            "feature_set": feature_set,
            "alpha": alpha,
            "inner_rmse_pp": inner_rmse,
        }
    predictions = pd.concat(held_out, ignore_index=True)
    return predictions, summarise(predictions, [column]), choices
