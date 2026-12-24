"""XJTU follow-up tests D and E, as fixed in docs/xjtu_design.md section 8 (commit 3e3b42e), after tests A to C were known.

    .venv/Scripts/python.exe -I scripts/run_xjtu_followup.py
Needs the output of scripts/run_xjtu_tests.py. Writes data/processed/xjtu/xjtu_followup.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -I leaves the project root off sys.path

import numpy as np
import pandas as pd

from scripts.run_cs2_transfer import check_oxford_sha, curves_for, jsonable
from scripts.run_xjtu_tests import (
    BATCHES,
    LABELS,
    absolute_features,
    criteria,
    decide_pair,
    load_xjtu,
    tables_for,
    test_a,
    test_b,
    transfer_result,
)
from src.battery import config
from src.battery.features import FEATURE_COLUMNS
from src.battery.models import TARGET, predict_ridge
from src.battery.transfer import resolve

HEADLINE_PAIRS = ("1->2", "1->3", "1->4")


def leave_one_batch_out_rmse(table: pd.DataFrame, alpha: float, columns=FEATURE_COLUMNS) -> float:
    errors = []
    for batch in table["batch"].unique():
        inner = table["batch"] == batch
        errors.append(predict_ridge(table[~inner], table[inner], columns, alpha) - table.loc[inner, TARGET].to_numpy())
    return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))


def test_d(target: int, tables: dict[int, dict], within: pd.DataFrame) -> dict:
    train = {
        key: pd.concat([tables[b][key].assign(batch=b) for b in BATCHES if b != target], ignore_index=True)
        for key in tables[target]
    }
    inner, key, alpha = min(
        (leave_one_batch_out_rmse(t, alpha), key, alpha) for key, t in train.items() for alpha in config.RIDGE_ALPHAS_M3
    )
    test = tables[target][key]
    estimate = test[["cell", "cycle_number"]].assign(estimate=predict_ridge(train[key], test, FEATURE_COLUMNS, alpha))
    r = transfer_result(within.merge(estimate, on=["cell", "cycle_number"], validate="one_to_one"), "estimate")
    return {
        **r,
        "choice": {"key": list(key), "alpha": alpha, "inner_rmse_pp": inner},
        "verdict": resolve(decide_pair, criteria(r, f"rest->{target}")),
    }


def read_d(d: dict[int, dict], single: dict) -> dict:
    """The reading of test D fixed in the design: against the best single-batch model for the same target."""
    best = {
        t: min(r["pooled"]["estimate"]["rmse_pp"] for pair, r in single.items() if pair.endswith(f"->{t}")) for t in d
    }
    better = [t for t in d if d[t]["pooled"]["estimate"]["rmse_pp"] < best[t]]
    if all(r["verdict"]["verdict"] == "transfers" for r in d.values()):
        reading = "variety repairs it"
    else:
        reading = "variety helps" if len(better) >= 3 else "variety does not help"
    return {"reading": reading, "best_single_rmse_pp": best, "better_than_best_single": better}


def main() -> None:
    previous = json.loads((config.XJTU_PROCESSED_DIR / "xjtu_summary.json").read_text(encoding="utf-8"))
    cycles, curves = load_xjtu()
    low, high = config.XJTU_EVAL_SPAN_V
    evaluated = cycles[(cycles["cc_start_V"] <= low) & (cycles["cc_end_V"] >= high)]
    with ProcessPoolExecutor(8) as pool:
        features = pd.concat(
            pool.map(
                absolute_features, [curves_for(curves[curves["cell"] == c], g) for c, g in evaluated.groupby("cell")]
            ),
            ignore_index=True,
        )
        tables = {
            name: {
                b: tables_for(
                    features[features["cell"].isin(evaluated.loc[evaluated["batch"] == b, "cell"])],
                    evaluated[evaluated["batch"] == b],
                    column,
                )
                for b in BATCHES
            }
            for name, column in LABELS.items()
        }
        saved = pd.read_parquet(config.XJTU_PROCESSED_DIR / "predictions.parquet").query("test == 'A'")
        within = {
            b: saved.loc[
                saved["pair"] == str(b), ["cell", "cycle_number", TARGET, "nested_ridge", "cycle_number_linear"]
            ]
            for b in BATCHES
        }
        d = dict(zip(BATCHES, pool.map(test_d, BATCHES, [tables["initial"]] * 4, [within[b] for b in BATCHES])))
        rated = {r["batch"]: r for r in pool.map(test_a, [(b, "rated", tables["rated"][b], True) for b in BATCHES])}
    for b in BATCHES:  # the nested models are rebuilt here; they must equal the first run
        if not np.isclose(
            rated[b]["pooled"]["nested_ridge"]["rmse_pp"],
            previous["test_a"]["rated"][str(b)]["pooled"]["nested_ridge"]["rmse_pp"],
        ):
            raise RuntimeError(f"batch {b}: the rebuilt within-batch model differs from the first run")
    e = test_b(tables["rated"], rated)
    changed = [p for p in HEADLINE_PAIRS if e[p]["verdict"]["verdict"] == "transfers"]
    out = {
        "test_d": d,
        "reading_d": read_d(d, previous["test_b"]),
        "test_e": e,
        "headline_pairs_that_transfer_with_rated_label": changed,
        "reading_e": "the reference explains the failure"
        if len(changed) >= 2
        else "the reference does not explain the failure",
        "oxford_outputs": check_oxford_sha(),
    }
    (config.XJTU_PROCESSED_DIR / "xjtu_followup.json").write_text(json.dumps(jsonable(out), indent=1), encoding="utf-8")
    for name, results in (("D rest->", d), ("E ", e)):
        for k, r in results.items():
            print(
                f"{name}{k}: {r['pooled']['estimate']['rmse_pp']:.2f} pp (bias {r['pooled']['estimate']['bias_pp']:+.2f}), R {r['R']['value']:.2f} "
                f"[{r['R']['ci'][0]:.2f}, {r['R']['ci'][1]:.2f}], over baseline {r['over_baseline']['value']:.2f}: {r['verdict']['verdict']}{' (unresolved)' if r['verdict']['unresolved'] else ''}"
            )
    print(out["reading_d"], "\n", out["reading_e"], changed, out["oxford_outputs"])


if __name__ == "__main__":
    main()
