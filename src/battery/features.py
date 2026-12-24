"""Partial-window features from the pseudo-OCV charge curve (OCVch)."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.battery import config

FEATURE_COLUMNS = ["window_charge_mAh", "ic_peak_height_mAh_per_V", "ic_peak_voltage_V"]
TEMPERATURE_COLUMN = "window_temperature_mean_degC"


def monotonic_charge_curve(voltage_V: np.ndarray, charge_mAh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly increasing voltage axis and the charge at each voltage, for a charge curve."""
    # Measurement noise makes voltage dip slightly while charge keeps rising; the running
    # maximum gives a monotonic voltage axis, and the first sample at each value is kept.
    unique_V, first_index = np.unique(np.maximum.accumulate(voltage_V), return_index=True)
    return unique_V, charge_mAh[first_index]


def charge_on_voltage_grid(
    unique_V: np.ndarray, charge_mAh: np.ndarray, window_V: tuple[float, float], step_V: float
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate charge at uniform voltage steps across the window."""
    low_V, high_V = window_V
    if unique_V[0] > low_V or unique_V[-1] < high_V:
        raise ValueError(f"curve spans {unique_V[0]:.3f}-{unique_V[-1]:.3f} V, does not cover window {window_V} V")
    grid_V = np.arange(low_V, high_V + step_V / 2, step_V)
    return grid_V, np.interp(grid_V, unique_V, charge_mAh)


def incremental_capacity(
    grid_charge_mAh: np.ndarray, step_V: float, window_points: int = config.SAVGOL_WINDOW_POINTS
) -> np.ndarray:
    """dQ/dV in mAh/V from charge on a uniform voltage grid, Savitzky-Golay smoothed."""
    return savgol_filter(grid_charge_mAh, window_points, config.SAVGOL_POLYORDER, deriv=1, delta=step_V)


def window_features(
    voltage_V: np.ndarray,
    charge_mAh: np.ndarray,
    temperature_degC: np.ndarray,
    window_V: tuple[float, float] = config.WINDOW_V,
    smoothing_points: int = config.SAVGOL_WINDOW_POINTS,
) -> dict[str, float]:
    """Charge gained across the window, dQ/dV peak height and position, and mean temperature."""
    unique_V, unique_charge_mAh = monotonic_charge_curve(voltage_V, charge_mAh)
    return _features_from_monotonic(
        unique_V, unique_charge_mAh, voltage_V, temperature_degC, window_V, smoothing_points
    )


def _features_from_monotonic(
    unique_V, unique_charge_mAh, voltage_V, temperature_degC, window_V, smoothing_points
) -> dict[str, float]:
    grid_V, grid_charge_mAh = charge_on_voltage_grid(unique_V, unique_charge_mAh, window_V, config.GRID_STEP_V)
    dq_dv = incremental_capacity(grid_charge_mAh, config.GRID_STEP_V, smoothing_points)
    peak = int(np.argmax(dq_dv))
    in_window = (voltage_V >= window_V[0]) & (voltage_V <= window_V[1])
    return {
        "window_charge_mAh": float(grid_charge_mAh[-1] - grid_charge_mAh[0]),
        "ic_peak_height_mAh_per_V": float(dq_dv[peak]),
        "ic_peak_voltage_V": float(grid_V[peak]),
        TEMPERATURE_COLUMN: float(np.mean(temperature_degC[in_window])),
    }


def build_features(
    ocv_charge_curves: pd.DataFrame,
    windows_V: Sequence[tuple[float, float]] = (config.WINDOW_V,),
    smoothing_points: Sequence[int] = (config.SAVGOL_WINDOW_POINTS,),
) -> pd.DataFrame:
    """One feature row per (window, smoothing width, cell, cycle_number) from OCVch rows of the curves table."""
    if set(ocv_charge_curves["curve_type"].unique()) != {"OCVch"}:
        raise ValueError("build_features expects only OCVch rows")
    rows = []
    for (cell, cycle_number), curve in ocv_charge_curves.groupby(["cell", "cycle_number"], observed=True, sort=True):
        voltage_V = curve["voltage_V"].to_numpy(np.float64)
        temperature_degC = curve["temperature_degC"].to_numpy(np.float64)
        # The monotonic curve is computed once per checkpoint and reused for every window.
        unique_V, unique_charge_mAh = monotonic_charge_curve(voltage_V, curve["charge_mAh"].to_numpy(np.float64))
        for window_V in windows_V:
            window_points = round((window_V[1] - window_V[0]) / config.GRID_STEP_V) + 1
            # A Savitzky-Golay filter cannot be longer than the window's grid; that pair is not built.
            for points in (p for p in smoothing_points if p <= window_points):
                features = _features_from_monotonic(
                    unique_V, unique_charge_mAh, voltage_V, temperature_degC, window_V, points
                )
                rows.append(
                    {
                        "window_start_V": window_V[0],
                        "window_end_V": window_V[1],
                        "savgol_window_points": points,
                        "cell": cell,
                        "cycle_number": cycle_number,
                        **features,
                    }
                )
    return pd.DataFrame(rows)
