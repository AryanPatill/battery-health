"""Data-quality flags per checkpoint. Rules and thresholds live in config; nothing is dropped."""

import numpy as np
import pandas as pd

from src.battery import config
from src.battery.features import TEMPERATURE_COLUMN


def is_temperature_sensor_fault(temperature_degC: pd.Series) -> pd.Series:
    low, high = config.TEMPERATURE_VALID_RANGE_degC
    return (temperature_degC < low) | (temperature_degC > high)


def mask_faulty_temperature(features: pd.DataFrame) -> pd.DataFrame:
    """Copy of features with sensor-fault window temperatures set to NaN (imputed later from training cells)."""
    masked = features.copy()
    masked.loc[is_temperature_sensor_fault(masked[TEMPERATURE_COLUMN]), TEMPERATURE_COLUMN] = np.nan
    return masked


def data_quality_table(checkpoints: pd.DataFrame, window_features: pd.DataFrame) -> pd.DataFrame:
    """One row per flagged (cell, cycle_number, issue) with the value, the rule and the action taken."""
    data = checkpoints.merge(window_features[["cell", "cycle_number", TEMPERATURE_COLUMN]], on=["cell", "cycle_number"])
    temperature = data[TEMPERATURE_COLUMN]
    fault = is_temperature_sensor_fault(temperature)
    off_setpoint = ~fault & ((temperature - config.CHAMBER_SETPOINT_degC).abs() > config.SETPOINT_TOLERANCE_degC)
    gap_mAh = data["ocv_discharge_capacity_mAh"] - data["capacity_mAh"]
    large_gap = gap_mAh - gap_mAh.median() > config.CAPACITY_GAP_EXCESS_mAh
    low_T, high_T = config.TEMPERATURE_VALID_RANGE_degC
    rules = [
        (
            fault,
            "temperature_sensor_fault",
            temperature,
            f"window mean temperature outside {low_T:g}-{high_T:g} degC",
            "kept; temperature feature set to missing and imputed with the training-cell median",
        ),
        (
            off_setpoint,
            "ocv_test_off_setpoint",
            temperature,
            f"window mean temperature more than {config.SETPOINT_TOLERANCE_degC:g} degC from {config.CHAMBER_SETPOINT_degC:g} degC",
            "kept; window temperature offered as a model feature",
        ),
        (
            large_gap,
            "capacity_gap_1c_vs_ocv",
            gap_mAh,
            f"pseudo-OCV minus 1C discharge capacity exceeds the median gap ({gap_mAh.median():.1f} mAh) "
            f"by more than {config.CAPACITY_GAP_EXCESS_mAh:g} mAh",
            "kept; informational only",
        ),
    ]
    frames = [
        pd.DataFrame(
            {
                "cell": data.loc[mask, "cell"].astype(str),
                "cycle_number": data.loc[mask, "cycle_number"],
                "issue": issue,
                "value": value[mask].round(2),
                "rule": rule,
                "action": action,
            }
        )
        for mask, issue, value, rule, action in rules
    ]
    return pd.concat([*frames, missing_checkpoints(checkpoints)], ignore_index=True)


def missing_checkpoints(checkpoints: pd.DataFrame) -> pd.DataFrame:
    """Rows for cycle numbers on the 100-cycle characterisation grid that have no checkpoint."""
    spacing = config.CHECKPOINT_SPACING_CYCLES
    rows = []
    for cell, group in checkpoints.groupby("cell", observed=True):
        present = set(group["cycle_number"])
        rows += [
            {
                "cell": str(cell),
                "cycle_number": cycle,
                "issue": "missing_checkpoint",
                "value": np.nan,
                "rule": f"no checkpoint at a multiple of {spacing} cycles inside the cell's tested range",
                "action": "none; fits use the checkpoints present and EOL interpolation spans the gap",
            }
            for cycle in range(0, int(group["cycle_number"].max()) + 1, spacing)
            if cycle not in present
        ]
    return pd.DataFrame(rows)
