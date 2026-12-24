"""XJTU tests A, B and C, exactly as fixed in docs/xjtu_design.md (commit 85a457f).

    .venv/Scripts/python.exe -I scripts/run_xjtu_tests.py
Reads the processed tables of scripts/ingest_xjtu.py. Writes data/processed/xjtu/xjtu_summary.json and
data/processed/xjtu/predictions.parquet, then checks that the Oxford outputs are unchanged.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -I leaves the project root off sys.path

import numpy as np
import pandas as pd

from scripts.run_cs2_transfer import (
    ARBIN,
    ZS_COLUMNS,
    ZS_DELTA_COLUMNS,
    add_start_of_life_deltas,
    check_oxford_sha,
    curves_for,
    jsonable,
    load_cs2,
    load_oxford,
    per_cell_metrics,
    ratio_with_ci,
    relative_features,
    zs_tables,
)
from src.battery import config
from src.battery.features import FEATURE_COLUMNS, build_features
from src.battery.models import (
    FEATURE_SETS,
    TARGET,
    error_metrics,
    evaluate_loco,
    evaluate_nested_loco,
    predict_cycle_number_linear,
    predict_ridge,
    select_configuration,
)
from src.battery.transfer import decide_soh_transfer, peak_voltage, resolve, within_soh_verdict, zero_shot

BATCHES = (1, 2, 3, 4)
LABELS = {"initial": "soh_initial_percent", "rated": "soh_rated_percent"}
WINDOW_KEY = ["window_start_V", "window_end_V", "savgol_window_points"]
F = config.TRANSFER_FACTOR_F


def load_xjtu() -> tuple[pd.DataFrame, pd.DataFrame]:
    cycles = (
        pd.read_parquet(config.XJTU_PROCESSED_DIR / "cycles.parquet")
        .query("usable")
        .sort_values(["cell", "cycle_number"])
    )
    reference = cycles.groupby("cell")["capacity_mAh"].transform(
        lambda q: q.iloc[: config.CS2_REFERENCE_CYCLES].median()
    )
    cycles["soh_initial_percent"] = 100 * cycles["capacity_mAh"] / reference
    cycles["soh_rated_percent"] = 100 * cycles["capacity_mAh"] / config.XJTU_NOMINAL_CAPACITY_mAh
    curves = pd.read_parquet(config.XJTU_PROCESSED_DIR / "charge_curves.parquet")
    # build_features checks the curve type to guard the Oxford pipeline; the CC charge plays the OCVch role.
    return cycles, curves.assign(curve_type="OCVch")


def absolute_features(curves: pd.DataFrame) -> pd.DataFrame:
    return build_features(curves, config.XJTU_CANDIDATE_WINDOWS_V, config.SAVGOL_CANDIDATE_POINTS)


def tables_for(features: pd.DataFrame, evaluated: pd.DataFrame, label: str) -> dict:
    labels = evaluated[["cell", "cycle_number"]].assign(**{TARGET: evaluated[label]})
    return {
        (float(k[0]), float(k[1]), int(k[2])): labels.merge(g, on=["cell", "cycle_number"], validate="one_to_one")
        for k, g in features.groupby(WINDOW_KEY)
    }


def test_a(job: tuple) -> dict:
    """Nested leave-one-cell-out inside one batch, and the configuration its whole data would choose (for test B)."""
    batch, label, tables, with_choice = job
    nested, _, choices = evaluate_nested_loco(tables, FEATURE_SETS, config.RIDGE_ALPHAS_M3, column="nested_ridge")
    baseline, _ = evaluate_loco(next(iter(tables.values())), {"cycle_number_linear": predict_cycle_number_linear})
    p = nested.merge(baseline.drop(columns=TARGET), on=["cell", "cycle_number"], validate="one_to_one")
    names = ("nested_ridge", "cycle_number_linear")
    per_cell, pooled = {n: per_cell_metrics(p, n) for n in names}, {n: error_metrics(p[TARGET], p[n]) for n in names}
    verdict = within_soh_verdict(
        *({c: m["rmse_pp"] for c, m in per_cell[n].items()} for n in names),
        *(pooled[n]["rmse_pp"] for n in names),
        min_cells=config.XJTU_MIN_CELLS_BETTER[batch],
    )
    choice = select_configuration(tables, FEATURE_SETS, config.RIDGE_ALPHAS_M3) if with_choice else None
    return {
        "batch": batch,
        "label": label,
        "n_cycles": len(p),
        "label_sd_pp": float(p[TARGET].std()),
        "label_range_percent": [float(p[TARGET].min()), float(p[TARGET].max())],
        "pooled": pooled,
        "per_cell": per_cell,
        "ratio": ratio_with_ci(p, *names),
        "verdict": verdict,
        "choices": choices,
        "batch_choice": choice,
        "predictions": p,
    }


def transfer_result(scored: pd.DataFrame, column: str) -> dict:
    return {
        "n_cycles": len(scored),
        "pooled": {
            c: error_metrics(scored[TARGET], scored[c]) for c in (column, "nested_ridge", "cycle_number_linear")
        },
        "per_cell": per_cell_metrics(scored, column),
        "R": ratio_with_ci(scored, column, "nested_ridge"),
        "over_baseline": ratio_with_ci(scored, column, "cycle_number_linear"),
    }


def decide_pair(passed: list[bool]) -> str:
    """passed = [R <= F, RMSE below the target batch's own cycle-number baseline] (design section 4)."""
    return "transfers" if passed[0] else "partly transfers" if passed[1] else "does not transfer"


def criteria(result: dict, name: str) -> list[dict]:
    return [
        {"name": f"R {name}", **result["R"], "threshold": F, "strict": False},
        {"name": f"{name} over baseline", **result["over_baseline"], "threshold": 1.0, "strict": True},
    ]


def test_b(tables: dict[int, dict], a: dict[int, dict]) -> dict:
    out = {}
    for source, target in permutations(BATCHES, 2):
        key, _, alpha, inner = a[source]["batch_choice"]
        test = tables[target][key]
        estimate = test[["cell", "cycle_number"]].assign(
            estimate=predict_ridge(tables[source][key], test, FEATURE_COLUMNS, alpha)
        )
        scored = a[target]["predictions"].merge(estimate, on=["cell", "cycle_number"], validate="one_to_one")
        r = transfer_result(scored, "estimate")
        out[f"{source}->{target}"] = {
            **r,
            "choice": {"key": list(key), "alpha": alpha, "inner_rmse_pp": inner},
            "verdict": resolve(decide_pair, criteria(r, f"{source}->{target}")),
            "predictions": scored,
        }
    return out


def reference_peaks(
    curves: pd.DataFrame, first: dict[str, list[int]], search_V: tuple[float, float]
) -> dict[str, float]:
    peaks = {}
    for cell, cycles in first.items():
        own = curves[(curves["cell"] == cell) & curves["cycle_number"].isin(cycles)]
        peaks[cell] = float(
            np.median(
                [
                    peak_voltage(c["voltage_V"].to_numpy(np.float64), c["charge_mAh"].to_numpy(np.float64), search_V)
                    for _, c in own.groupby("cycle_number")
                ]
            )
        )
    return peaks


def first_cycles(cycles: pd.DataFrame, n: int) -> dict[str, list[int]]:
    return {cell: g["cycle_number"].iloc[:n].tolist() for cell, g in cycles.sort_values("cycle_number").groupby("cell")}


def covered(cycles: pd.DataFrame, v_ref: dict[str, float], d_lo: float, d_hi: float) -> pd.Series:
    ref = cycles["cell"].map(v_ref)
    return (cycles["cc_start_V"] <= ref - d_lo) & (cycles["cc_end_V"] >= ref + d_hi)


def relative_table(cycles, curves, v_ref, pairs, rated_mAh, first) -> pd.DataFrame:
    """Peak-relative features on the cycles that cover every pair, so that all configurations use the same rows."""
    parts = [
        relative_features(curves_for(curves[curves["cell"] == cell], g), cell, v_ref[cell], pairs, rated_mAh)
        for cell, g in cycles.groupby("cell")
    ]
    return add_start_of_life_deltas(pd.concat(parts, ignore_index=True), first)


def test_c(cycles: pd.DataFrame, curves: pd.DataFrame, a: dict[int, dict]) -> dict:
    first = first_cycles(cycles, config.CS2_REFERENCE_CYCLES)
    v_ref = reference_peaks(curves, first, config.XJTU_PEAK_SEARCH_V)
    ox_checkpoints, ox_curves = load_oxford()
    ox_first = {cell: [0] for cell in ox_checkpoints["cell"].unique()}
    cs2_kept, cs2_range, cs2_curves = load_cs2()
    cs2_range = cs2_range[cs2_range["cell"].isin(ARBIN)]
    cs2_first = first_cycles(cs2_kept[cs2_kept["cell"].isin(ARBIN)], config.CS2_REFERENCE_CYCLES)
    cs2_ref = reference_peaks(cs2_curves, cs2_first, config.CS2_PEAK_SEARCH_V)
    ox_ref = reference_peaks(ox_curves, ox_first, config.OXFORD_PEAK_SEARCH_V)
    all_pairs = [(lo, hi) for lo in config.ZERO_SHOT_D_LO_V for hi in config.ZERO_SHOT_D_HI_V]
    out = {"v_ref_V": {"xjtu": v_ref, "oxford": ox_ref, "cs2": cs2_ref}, "sources": {}}
    for source in ("oxford", "cs2"):
        for batch in BATCHES:
            target = cycles[cycles["batch"] == batch]
            shares = {
                p: [float(covered(target, v_ref, *p).mean())]
                + ([float(covered(cs2_range, cs2_ref, *p).mean())] if source == "cs2" else [])
                for p in all_pairs
            }
            pairs = [p for p, s in shares.items() if min(s) >= config.ZERO_SHOT_MIN_COVERAGE]
            if not pairs:
                out["sources"][f"{source}->{batch}"] = {
                    "verdict": {"verdict": "NOT RUN: no window is covered in 95 % of the cycles"}
                }
                continue
            keep = np.logical_and.reduce([covered(target, v_ref, *p) for p in pairs])
            target_f = relative_table(
                target[keep],
                curves,
                v_ref,
                pairs,
                config.XJTU_NOMINAL_CAPACITY_mAh,
                {c: first[c] for c in target["cell"].unique()},
            )
            if source == "oxford":
                labels = ox_checkpoints[["cell", "cycle_number"]].assign(
                    **{TARGET: ox_checkpoints["soh_initial_percent"]}
                )
                source_f = relative_table(
                    ox_checkpoints[["cell", "cycle_number"]],
                    ox_curves,
                    ox_ref,
                    pairs,
                    config.NOMINAL_CAPACITY_mAh,
                    ox_first,
                )
            else:
                rows = cs2_range[np.logical_and.reduce([covered(cs2_range, cs2_ref, *p) for p in pairs])]
                labels = rows[["cell", "cycle_number"]].assign(**{TARGET: rows["soh_initial_percent"]})
                source_f = relative_table(rows, cs2_curves, cs2_ref, pairs, config.CS2_NOMINAL_CAPACITY_mAh, cs2_first)
            result = {
                "pairs": pairs,
                "pair_coverage": {f"{p[0]:.2f}/{p[1]:.2f}": s for p, s in shares.items()},
                "n_source_cycles": len(labels),
            }
            for variant, columns in (("2a", ZS_COLUMNS), ("2b", ZS_DELTA_COLUMNS)):
                estimate, choice = zero_shot(
                    zs_tables(source_f, labels), zs_tables(target_f, None), columns, config.RIDGE_ALPHAS_M3
                )
                scored = a[batch]["predictions"].merge(estimate, on=["cell", "cycle_number"], validate="one_to_one")
                result[variant] = {**transfer_result(scored, "estimate"), "choice": choice, "predictions": scored}
            result["verdict"] = resolve(
                decide_soh_transfer,
                [criteria(result["2a"], "2a")[0], criteria(result["2b"], "2b")[0], criteria(result["2a"], "2a")[1]],
            )
            out["sources"][f"{source}->{batch}"] = result
    return out


def main() -> None:
    cycles, curves = load_xjtu()
    low, high = config.XJTU_EVAL_SPAN_V
    evaluated = cycles[(cycles["cc_start_V"] <= low) & (cycles["cc_end_V"] >= high)]
    with ProcessPoolExecutor(8) as pool:
        by_cell = [curves_for(curves[curves["cell"] == cell], g) for cell, g in evaluated.groupby("cell")]
        features = pd.concat(pool.map(absolute_features, by_cell), ignore_index=True)
        tables = {
            (b, name): tables_for(
                features[features["cell"].isin(evaluated.loc[evaluated["batch"] == b, "cell"])],
                evaluated[evaluated["batch"] == b],
                column,
            )
            for b in BATCHES
            for name, column in LABELS.items()
        }
        results = list(pool.map(test_a, [(b, name, t, name == "initial") for (b, name), t in tables.items()]))
    a = {name: {r["batch"]: r for r in results if r["label"] == name} for name in LABELS}
    b = test_b({batch: tables[batch, "initial"] for batch in BATCHES}, a["initial"])
    c = test_c(cycles, curves, a["initial"])
    summary = {
        "design_commit": "85a457f",
        "usable_cycles": cycles.groupby("batch").size().to_dict(),
        "evaluated_cycles": evaluated.groupby("batch").size().to_dict(),
        "test_a": a,
        "test_b": b,
        "test_c": c,
        "oxford_outputs": check_oxford_sha(),
    }
    (config.XJTU_PROCESSED_DIR / "xjtu_summary.json").write_text(
        json.dumps(jsonable(summary), indent=1), encoding="utf-8"
    )
    kept = [r["predictions"].assign(test="A", pair=str(k)) for k, r in a["initial"].items()] + [
        r["predictions"].assign(test="B", pair=k) for k, r in b.items()
    ]
    kept += [
        r[v]["predictions"].assign(test=f"C {v}", pair=k)
        for k, r in c["sources"].items()
        for v in ("2a", "2b")
        if v in r
    ]
    pd.concat(kept, ignore_index=True).to_parquet(config.XJTU_PROCESSED_DIR / "predictions.parquet", index=False)
    print_summary(summary)


def print_summary(s: dict) -> None:
    for name, by_batch in s["test_a"].items():
        for batch, r in by_batch.items():
            print(
                f"A {name:8s} batch {batch}: {r['pooled']['nested_ridge']['rmse_pp']:.2f} vs baseline {r['pooled']['cycle_number_linear']['rmse_pp']:.2f} pp, "
                f"label sd {r['label_sd_pp']:.2f}, wins {r['verdict']['cells_better']}/{r['verdict']['n_cells']}: {r['verdict']['verdict']}"
            )
    for pair, r in s["test_b"].items():
        print(
            f"B {pair}: {r['pooled']['estimate']['rmse_pp']:.2f} pp (bias {r['pooled']['estimate']['bias_pp']:+.2f}), R {r['R']['value']:.2f} "
            f"[{r['R']['ci'][0]:.2f}, {r['R']['ci'][1]:.2f}], over baseline {r['over_baseline']['value']:.2f}: {r['verdict']['verdict']}{' (unresolved)' if r['verdict']['unresolved'] else ''}"
        )
    for pair, r in s["test_c"]["sources"].items():
        for v in ("2a", "2b"):
            if v in r:
                print(
                    f"C {pair} {v}: {r[v]['pooled']['estimate']['rmse_pp']:.2f} pp (bias {r[v]['pooled']['estimate']['bias_pp']:+.2f}), R {r[v]['R']['value']:.2f} "
                    f"[{r[v]['R']['ci'][0]:.2f}, {r[v]['R']['ci'][1]:.2f}], over baseline {r[v]['over_baseline']['value']:.2f}, n {r[v]['n_cycles']}"
                )
        print(f"C {pair}: {r['verdict']['verdict']}{' (unresolved)' if r['verdict'].get('unresolved') else ''}")
    print("Oxford outputs:", s["oxford_outputs"])


if __name__ == "__main__":
    main()
