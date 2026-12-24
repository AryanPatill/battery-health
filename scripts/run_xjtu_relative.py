"""XJTU test F, as fixed in docs/xjtu_design.md section 9 (commit c135c76), after the independent review.

    .venv/Scripts/python.exe -I scripts/run_xjtu_relative.py
Test B and test D again, with windows placed relative to each cell's own first peak (the features of test C).
Needs the output of the two earlier scripts. Writes data/processed/xjtu/xjtu_relative.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -I leaves the project root off sys.path

import numpy as np
import pandas as pd

from scripts.run_cs2_transfer import ZS_COLUMNS, ZS_DELTA_COLUMNS, check_oxford_sha, curves_for, jsonable, zs_tables
from scripts.run_xjtu_followup import leave_one_batch_out_rmse, read_d
from scripts.run_xjtu_tests import (
    BATCHES,
    LABELS,
    absolute_features,
    covered,
    criteria,
    decide_pair,
    first_cycles,
    load_xjtu,
    reference_peaks,
    relative_table,
    tables_for,
    test_a,
    transfer_result,
)
from src.battery import config
from src.battery.models import TARGET, predict_ridge, select_configuration
from src.battery.transfer import resolve

VARIANTS = {"2a": list(ZS_COLUMNS), "2b": list(ZS_DELTA_COLUMNS)}
MAX_FAILING_PAIRS = 6


def score(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str], alpha: float, within: pd.DataFrame, name: str
) -> dict:
    estimate = test[["cell", "cycle_number"]].assign(estimate=predict_ridge(train, test, columns, alpha))
    r = transfer_result(within.merge(estimate, on=["cell", "cycle_number"], validate="one_to_one"), "estimate")
    return {**r, "verdict": resolve(decide_pair, criteria(r, name))}


def pairs_and_mixed(job: tuple) -> dict:
    """All 12 pairs and the four "three uses at once" models for one variant and one label."""
    tables, within, columns = job
    choice = {b: select_configuration(tables[b], {"relative": columns}, config.RIDGE_ALPHAS_M3) for b in BATCHES}
    single = {
        f"{s}->{t}": {
            **score(tables[s][choice[s][0]], tables[t][choice[s][0]], columns, choice[s][2], within[t], f"{s}->{t}"),
            "choice": {"key": list(choice[s][0]), "alpha": choice[s][2], "inner_rmse_pp": choice[s][3]},
        }
        for s, t in permutations(BATCHES, 2)
    }
    mixed = {}
    for t in BATCHES:
        train = {
            key: pd.concat([tables[b][key].assign(batch=b) for b in BATCHES if b != t], ignore_index=True)
            for key in tables[t]
        }
        inner, key, alpha = min(
            (leave_one_batch_out_rmse(d, a, columns), key, a)
            for key, d in train.items()
            for a in config.RIDGE_ALPHAS_M3
        )
        mixed[t] = {
            **score(train[key], tables[t][key], columns, alpha, within[t], f"rest->{t}"),
            "choice": {"key": list(key), "alpha": alpha, "inner_rmse_pp": inner},
        }
    counts = pd.Series([r["verdict"]["verdict"] for r in single.values()]).value_counts().to_dict()
    return {
        "pairs": single,
        "counts": counts,
        "unresolved": [p for p, r in single.items() if r["verdict"]["unresolved"]],
        "mixed": mixed,
        "mixed_reading": read_d(mixed, single),
    }


def reading(failing: list[int]) -> str:
    """failing = pairs with "does not transfer" in each of the four cases (variant x label)."""
    good = [n <= MAX_FAILING_PAIRS for n in failing]
    return (
        "a main cause"
        if all(good)
        else "a part of the cause, depending on the choices"
        if any(good)
        else "not the cause"
    )


def main() -> None:
    previous = json.loads((config.XJTU_PROCESSED_DIR / "xjtu_summary.json").read_text(encoding="utf-8"))
    cycles, curves = load_xjtu()
    low, high = config.XJTU_EVAL_SPAN_V
    evaluated = cycles[(cycles["cc_start_V"] <= low) & (cycles["cc_end_V"] >= high)]
    first = first_cycles(cycles, config.CS2_REFERENCE_CYCLES)
    v_ref = reference_peaks(curves, first, config.XJTU_PEAK_SEARCH_V)
    windows = [(lo, hi) for lo in config.ZERO_SHOT_D_LO_V for hi in config.ZERO_SHOT_D_HI_V]
    if not all(covered(evaluated, v_ref, *w).all() for w in windows):
        raise RuntimeError(
            "some evaluated cycles do not cover every relative window, so the rows would differ from test B"
        )
    with ProcessPoolExecutor(8) as pool:
        # the reference model of each batch is the one of test A; it is rebuilt here and must equal the first run
        absolute = pd.concat(
            pool.map(
                absolute_features, [curves_for(curves[curves["cell"] == c], g) for c, g in evaluated.groupby("cell")]
            ),
            ignore_index=True,
        )
        jobs = [
            (
                b,
                name,
                tables_for(
                    absolute[absolute["cell"].isin(evaluated.loc[evaluated["batch"] == b, "cell"])],
                    evaluated[evaluated["batch"] == b],
                    column,
                ),
                False,
            )
            for name, column in LABELS.items()
            for b in BATCHES
        ]
        within = {name: {} for name in LABELS}
        for r in pool.map(test_a, jobs):
            if not np.isclose(
                r["pooled"]["nested_ridge"]["rmse_pp"],
                previous["test_a"][r["label"]][str(r["batch"])]["pooled"]["nested_ridge"]["rmse_pp"],
            ):
                raise RuntimeError(f"batch {r['batch']}: the rebuilt within-batch model differs from the first run")
            within[r["label"]][r["batch"]] = r["predictions"]
        early = cycles[[c in first[cell] for cell, c in zip(cycles["cell"], cycles["cycle_number"])]]
        rows = pd.concat([evaluated, early]).drop_duplicates(
            ["cell", "cycle_number"]
        )  # the start-of-life value needs the first five cycles
        rows = rows[np.logical_and.reduce([covered(rows, v_ref, *w) for w in windows])]
        relative = relative_table(rows, curves, v_ref, windows, config.XJTU_NOMINAL_CAPACITY_mAh, first)
        relative = relative.merge(evaluated[["cell", "cycle_number"]], on=["cell", "cycle_number"])
        by_label = {
            name: {
                b: zs_tables(
                    relative[relative["cell"].isin(g["cell"].unique())],
                    g[["cell", "cycle_number"]].assign(**{TARGET: g[column]}),
                )
                for b, g in evaluated.groupby("batch")
            }
            for name, column in LABELS.items()
        }
        cases = [(v, name) for v in VARIANTS for name in LABELS]
        results = dict(
            zip(
                [f"{v} {name}" for v, name in cases],
                pool.map(pairs_and_mixed, [(by_label[name], within[name], VARIANTS[v]) for v, name in cases]),
            )
        )
    out = {
        "design_commit": "c135c76",
        "peak_V": v_ref,
        "cases": results,
        "reading": reading([r["counts"].get("does not transfer", 0) for r in results.values()]),
        "oxford_outputs": check_oxford_sha(),
    }
    (config.XJTU_PROCESSED_DIR / "xjtu_relative.json").write_text(json.dumps(jsonable(out), indent=1), encoding="utf-8")
    for case, r in results.items():
        print(case, r["counts"], "unresolved", r["unresolved"])
        for k, q in [*r["pairs"].items(), *((f"rest->{t}", m) for t, m in r["mixed"].items())]:
            print(
                f"  {k}: {q['pooled']['estimate']['rmse_pp']:.2f} pp (bias {q['pooled']['estimate']['bias_pp']:+.2f}), R {q['R']['value']:.2f} "
                f"[{q['R']['ci'][0]:.2f}, {q['R']['ci'][1]:.2f}], over baseline {q['over_baseline']['value']:.2f}: {q['verdict']['verdict']}"
            )
        print("  mixed:", r["mixed_reading"])
    print("placement of the windows:", out["reading"], "|", out["oxford_outputs"])


if __name__ == "__main__":
    main()
