"""Load the Oxford .mat file once and write tidy Parquet tables with schema checks."""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

from src.battery import config

CURVE_TYPES = ("C1ch", "C1dc", "OCVch", "OCVdc")
SECONDS_PER_DAY = 86400.0


def load_mat(path: Path) -> dict:
    return scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)


def _cell_keys(mat: dict) -> list[str]:
    # Sort by number so Cell10 (if a later file had one) would not land between Cell1 and Cell2.
    return sorted((k for k in mat if k.startswith("Cell")), key=lambda k: int(k[4:]))


def _curve_frame(cell: str, cycle_number: int, curve_type: str, curve) -> pd.DataFrame:
    time_days = np.asarray(curve.t, dtype=float)
    # float32 keeps the ~19 M-row table small; 0.04 mV and 0.05 mAh resolutions fit easily.
    return pd.DataFrame(
        {
            "cell": cell,
            "cycle_number": cycle_number,
            "curve_type": curve_type,
            "t_s": ((time_days - time_days[0]) * SECONDS_PER_DAY).astype(np.float32),
            "voltage_V": np.asarray(curve.v, dtype=np.float32),
            "charge_mAh": np.asarray(curve.q, dtype=np.float32),
            "temperature_degC": np.asarray(curve.T, dtype=np.float32),
        }
    )


def build_tables(mat: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (checkpoints, curves) tables from a loaded .mat dictionary."""
    checkpoint_rows, curve_frames = [], []
    for cell in _cell_keys(mat):
        cell_struct = mat[cell]
        for field in cell_struct._fieldnames:
            cycle_number = int(field.removeprefix("cyc"))
            checkpoint = getattr(cell_struct, field)
            discharge = checkpoint.C1dc
            # Discharge charge is recorded as negative, so capacity is the largest magnitude.
            capacity_mAh = float(np.max(np.abs(discharge.q)))
            checkpoint_rows.append(
                {
                    "cell": cell,
                    "cycle_number": cycle_number,
                    "capacity_mAh": capacity_mAh,
                    "soh_percent": 100.0 * capacity_mAh / config.NOMINAL_CAPACITY_mAh,
                    # Kept to cross-check the 1C capacity in the data-quality table.
                    "ocv_discharge_capacity_mAh": float(np.max(np.abs(checkpoint.OCVdc.q))),
                    "temperature_mean_degC": float(np.mean(discharge.T)),
                }
            )
            for curve_type in CURVE_TYPES:
                curve_frames.append(_curve_frame(cell, cycle_number, curve_type, getattr(checkpoint, curve_type)))
    checkpoints = pd.DataFrame(checkpoint_rows)
    curves = pd.concat(curve_frames, ignore_index=True)
    for frame in (checkpoints, curves):
        frame["cell"] = frame["cell"].astype("category")
    curves["curve_type"] = curves["curve_type"].astype("category")
    return checkpoints, curves


def validate_checkpoints(checkpoints: pd.DataFrame) -> None:
    """Raise ValueError if cycle numbers are not increasing or capacity is unphysical."""
    if checkpoints.isna().any().any():
        raise ValueError("checkpoints table contains NaN")
    for cell, group in checkpoints.groupby("cell", observed=True, sort=False):
        if not np.all(np.diff(group["cycle_number"].to_numpy()) > 0):
            raise ValueError(f"{cell}: cycle numbers are not strictly increasing")
    low, high = config.CAPACITY_RANGE_mAh
    bad = checkpoints[(checkpoints["capacity_mAh"] <= low) | (checkpoints["capacity_mAh"] > high)]
    if len(bad):
        raise ValueError(f"capacity outside ({low}, {high}] mAh:\n{bad.head()}")


def validate_curves(curves: pd.DataFrame) -> None:
    """Raise ValueError if any voltage sample is outside the physical range or data is missing."""
    if curves.isna().any().any():
        raise ValueError("curves table contains NaN")
    low, high = config.VOLTAGE_RANGE_V
    bad = curves[(curves["voltage_V"] < low) | (curves["voltage_V"] > high)]
    if len(bad):
        raise ValueError(f"{len(bad)} voltage samples outside [{low}, {high}] V:\n{bad.head()}")


def run_ingest(mat_path: Path, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, validate, and write checkpoints.parquet and curves.parquet. Returns both tables."""
    checkpoints, curves = build_tables(load_mat(mat_path))
    validate_checkpoints(checkpoints)
    validate_curves(curves)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints.to_parquet(out_dir / "checkpoints.parquet", index=False)
    curves.to_parquet(out_dir / "curves.parquet", index=False)
    return checkpoints, curves
