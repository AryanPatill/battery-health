"""Reader for the XJTU battery dataset (Wang et al. 2024, doi 10.5281/zenodo.10963339), batches 1 to 4.

One MATLAB file per cell: "data" holds one record per cycle (a charge, a rest, a discharge, a rest) and "summary" the
tester's capacity per cycle. The file is treated as untrusted input: structure, units and current direction are checked.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

from src.battery import config

FIELDS = ["relative_time_min", "voltage_V", "current_A", "capacity_Ah", "temperature_C", "description"]
FILE_NAME = re.compile(r"^(2C|3C|R2\.5|R3)_battery-(\d+)$")
DESCRIPTION = re.compile(r"^([\d.]+)C charge and ([\d.]+)C discharge( to 3V)?( \[test capacity\])?$")
CYCLE_COLUMNS = [
    "cell",
    "batch",
    "cycle_number",
    "description",
    "charge_C",
    "discharge_C",
    "capacity_mAh",
    "summary_mAh",
    "integrated_mAh",
    "cc_start_V",
    "cc_end_V",
    "cc_charge_mAh",
    "charge_mAh",
    "charge_start_temperature_degC",
    "discharge_end_V",
    "flag",
]


def integrate_mAh(t_min: np.ndarray, current_A: np.ndarray) -> np.ndarray:
    """Charge passed up to each sample (mAh), trapezoidal; the tester's own counter is rounded to 1 mAh."""
    step_h = np.diff(t_min) / 60.0
    return np.concatenate([[0.0], np.cumsum(1000.0 * step_h * (current_A[:-1] + current_A[1:]) / 2.0)])


def runs(sign: np.ndarray, wanted: int) -> list[slice]:
    """Contiguous runs where sign == wanted, longest first."""
    edges = np.flatnonzero(np.diff(np.r_[0, (sign == wanted).astype(int), 0]))
    found = [slice(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
    return sorted(found, key=lambda s: s.start - s.stop)


def constant_current_part(voltage_V: np.ndarray, current_A: np.ndarray, setpoint_A: float) -> slice:
    """Samples at the constant charge current, up to and including the first one at the 4.2 V hold."""
    at_setpoint = np.abs(current_A - setpoint_A) <= config.XJTU_CURRENT_TOLERANCE_FRACTION * setpoint_A
    if not at_setpoint.any():
        return slice(0, 0)
    start = int(np.argmax(at_setpoint))
    reached = np.flatnonzero(voltage_V[start:] >= config.XJTU_CV_REACHED_V)
    leaves = np.flatnonzero(~at_setpoint[start:])
    ends = [int(x[0]) + extra for x, extra in ((reached, 1), (leaves, 0)) if x.size]
    return slice(start, start + min(ends)) if ends else slice(start, len(voltage_V))


def read_cycle(record, cell: str, batch: int, number: int, summary_mAh: float) -> tuple[dict, pd.DataFrame | None]:
    """One table row and the constant-current charge curve of one cycle."""
    missing = [f for f in FIELDS if not hasattr(record, f)]
    if missing:
        raise ValueError(f"{cell} cycle {number}: fields missing: {missing}")
    match = DESCRIPTION.match(str(record.description).strip())
    if match is None:
        raise ValueError(f"{cell} cycle {number}: unknown description {record.description!r}")
    t, v, i, q, temperature = (np.atleast_1d(np.asarray(getattr(record, f), float)) for f in FIELDS[:5])
    if len({len(x) for x in (t, v, i, q, temperature)}) != 1:
        raise ValueError(f"{cell} cycle {number}: channels have different lengths")
    charge_C, discharge_C = float(match[1]), float(match[2])
    row = dict.fromkeys(CYCLE_COLUMNS, np.nan) | {
        "cell": cell,
        "batch": batch,
        "cycle_number": number,
        "description": match[0],
        "charge_C": charge_C,
        "discharge_C": discharge_C,
        "summary_mAh": summary_mAh,
        "flag": "",
    }
    flags = []
    sign = np.where(np.abs(i) < config.XJTU_REST_CURRENT_A, 0, np.sign(i)).astype(int)
    charge, discharge = runs(sign, 1), runs(sign, -1)
    if not charge or not discharge:
        return row | {"flag": "no charge" if not charge else "no discharge"}, None
    c, d = charge[0], discharge[0]
    if c.start > d.start:
        flags.append("order")
    row["capacity_mAh"] = 1000.0 * float(q[d].max())
    row["integrated_mAh"] = -float(integrate_mAh(t[d], i[d])[-1])
    row["discharge_end_V"] = float(v[d][-1])
    row["charge_start_temperature_degC"] = float(temperature[c][0])
    charged = integrate_mAh(t[c], i[c])
    row["charge_mAh"] = float(charged[-1])
    if np.any(np.diff(t[c]) < 0) or np.any(np.diff(t[d]) < 0):
        flags.append("time")
    if abs(row["integrated_mAh"] - row["capacity_mAh"]) > config.XJTU_COUNTER_TOLERANCE_mAh:
        flags.append("counter")
    if not v[d].min() <= (3.0 if match[3] else 2.5) + 0.01:
        flags.append("incomplete discharge")
    cc = constant_current_part(v[c], i[c], charge_C * config.XJTU_NOMINAL_CAPACITY_mAh / 1000.0)
    if cc.stop - cc.start < 20:
        return row | {"flag": ";".join([*flags, "no constant current"])}, None
    row |= {
        "cc_start_V": float(v[c][cc][0]),
        "cc_end_V": float(v[c][cc].max()),
        "cc_charge_mAh": float(charged[cc][-1] - charged[cc][0]),
        "flag": ";".join(flags),
    }
    curve = pd.DataFrame(
        {
            "cell": cell,
            "cycle_number": number,
            "voltage_V": v[c][cc],
            "charge_mAh": charged[cc],
            "temperature_degC": temperature[c][cc],
        }
    )
    return row, curve


def read_cell(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cycle table and constant-current charge curves of one cell file."""
    name = FILE_NAME.match(path.stem)
    if name is None:
        raise ValueError(f"{path.name}: not a file name of batches 1 to 4")
    batch = {"2C": 1, "3C": 2, "R2.5": 3, "R3": 4}[name[1]]
    cell = f"B{batch}-{int(name[2]):02d}"
    content = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["data", "summary"])
    records, summary = content["data"], 1000.0 * np.asarray(content["summary"].discharge_capacity_Ah, float)
    if len(records) != len(summary):
        raise ValueError(f"{path.name}: {len(records)} cycles but {len(summary)} summary values")
    rows, curves = zip(*(read_cycle(r, cell, batch, k + 1, float(s)) for k, (r, s) in enumerate(zip(records, summary))))
    return pd.DataFrame(list(rows), columns=CYCLE_COLUMNS), pd.concat(
        [c for c in curves if c is not None], ignore_index=True
    )
