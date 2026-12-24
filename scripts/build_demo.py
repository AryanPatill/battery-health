"""Build demo/data.js, the numbers behind demo/index.html, from the pipeline results.

Run after all pipelines (docs/full_report.md lists them):
    .venv\\Scripts\\python.exe -m scripts.build_demo
Nothing is refitted here. dQ/dV curves are drawn with the project's own feature code.
The data is a script, not JSON, so the page also opens straight from the folder.
"""

import json
from pathlib import Path

import pandas as pd

from src.battery import features

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "demo" / "data.js"
HEADER = (
    "/* Built by scripts/build_demo.py. Derived from Oxford Battery Degradation Dataset 1, available under ODbL 1.0. */"
)
CURVE_SPAN_V = (3.5, 4.1)
CURVE_SMOOTHING_POINTS = 21  # 40 mV, for the picture only; the model picks its own smoothing per cell
KEEP_EVERY = 2  # 4 mV between drawn points
METHODS = ("power_law_prior", "linear_extrapolation")
LIMIT = 1.5  # error against a model trained on the same use, fixed in the designs of the transfer tests
USES = {"1": "Simple", "2": "Fast charge", "3": "Changing load", "4": "Changing load, part empty"}  # XJTU batches


def build_cells() -> list[dict]:
    pred = pd.read_parquet(PROCESSED / "loco_predictions.parquet")
    curves = pd.read_parquet(
        PROCESSED / "curves.parquet",
        filters=[("curve_type", "==", "OCVch")],
        columns=["cell", "cycle_number", "voltage_V", "charge_mAh"],
    )
    dqdv = {}
    for key, c in curves.groupby(["cell", "cycle_number"], observed=True):
        v, q = features.monotonic_charge_curve(c["voltage_V"].to_numpy(float), c["charge_mAh"].to_numpy(float))
        _, grid = features.charge_on_voltage_grid(v, q, CURVE_SPAN_V, features.config.GRID_STEP_V)
        dqdv[key] = (
            features.incremental_capacity(grid, features.config.GRID_STEP_V, CURVE_SMOOTHING_POINTS)[::KEEP_EVERY]
            .round()
            .astype(int)
            .tolist()
        )
    return [
        {
            "cell": cell,
            "cycle": g["cycle_number"].tolist(),
            **{
                name: g[col].round(2).tolist()
                for name, col in (
                    ("measured", "soh_percent"),
                    ("estimate", "nested_ridge_m3"),
                    ("baseline", "cycle_number_linear"),
                )
            },
            "dqdv": [dqdv[cell, n] for n in g["cycle_number"]],
        }
        for cell, g in pred.sort_values("cycle_number").groupby("cell")
    ]


def build_uses() -> list[dict]:
    """For each way of using the same battery type: the error of a model trained there, elsewhere, and of counting cycles.
    `fixed` reads the same voltages in every cell, `moving` follows each cell's first peak (variant 2a of test F: the same features, only moved)."""
    s, f, g = (
        json.loads((PROCESSED / "xjtu" / name).read_text(encoding="utf-8"))
        for name in ("xjtu_summary.json", "xjtu_followup.json", "xjtu_relative.json")
    )
    moving = g["cases"]["2a initial"]
    rmse = lambda r, column: r["pooled"][column]["rmse_pp"]
    one = lambda r: {
        "rmse": rmse(r, "estimate"),
        "over_limit": r["R"]["value"] > LIMIT,
        "limit_in_range": r["R"]["ci"][0] <= LIMIT <= r["R"]["ci"][1],
    }
    both = lambda fixed, moved: {"fixed": one(fixed), "moving": one(moved)}
    return [
        {
            "id": b,
            "name": name,
            "own": rmse(s["test_a"]["initial"][b], "nested_ridge"),
            "baseline": rmse(s["test_a"]["initial"][b], "cycle_number_linear"),
            "works": s["test_a"]["initial"][b]["verdict"]["verdict"],
            "cells_better": s["test_a"]["initial"][b]["verdict"]["cells_better"],
            "cells": s["test_a"]["initial"][b]["verdict"]["n_cells"],
            "n_cycles": s["test_a"]["initial"][b]["n_cycles"],
            "other": [
                {"from": USES[a], **both(s["test_b"][f"{a}->{b}"], moving["pairs"][f"{a}->{b}"])}
                for a in USES
                if a != b
            ],
            "mixed": both(f["test_d"][b], moving["mixed"][b]),
        }
        for b, name in USES.items()
    ]


def failing_pairs() -> dict:
    """How many of the 12 pairs do not transfer: fixed voltages (tests B and E) and moving voltages (the four cases of test F)."""
    s, f, g = (
        json.loads((PROCESSED / "xjtu" / name).read_text(encoding="utf-8"))
        for name in ("xjtu_summary.json", "xjtu_followup.json", "xjtu_relative.json")
    )
    count = lambda pairs: sum(r["verdict"]["verdict"] == "does not transfer" for r in pairs.values())
    return {
        "fixed": [count(s["test_b"]), count(f["test_e"])],
        "moving": [count(c["pairs"]) for c in g["cases"].values()],
        "pairs": len(s["test_b"]),
    }


def build() -> dict:
    r = json.loads((PROCESSED / "results.json").read_text(encoding="utf-8"))
    t = json.loads((PROCESSED / "calce_cs2" / "cs2_transfer_summary.json").read_text(encoding="utf-8"))
    rate = json.loads((PROCESSED / "calce_cs2" / "cs2_charge_rate_summary.json").read_text(encoding="utf-8"))
    nested, base = (
        r["soh_nested_m3"]["metrics"]["nested_ridge_m3"],
        r["soh_fixed_window"]["metrics"]["cycle_number_linear"],
    )
    keep = (
        "cell",
        "horizon_cycles",
        "history",
        "method",
        "actual_eol_cycle",
        "predicted_eol_cycle",
        "interval_low_cycle",
        "interval_high_cycle",
        "abs_error_cycles",
    )
    rul = [
        {k: (round(x[k]) if isinstance(x.get(k), float) else x.get(k)) for k in keep}
        for x in r["rul"]["rows"]
        if x["threshold_percent"] == 80 and x["method"] in METHODS
    ]
    mae = [
        {k: s[k] for k in ("history", "method", "horizon_cycles", "mae_cycles")}
        for s in r["rul"]["summary"]
        if s["threshold_percent"] == 80 and s["method"] in METHODS
    ]
    one, two = t["test1"]["initial"], t["test2"]["initial"]["2a"]
    return {
        "cells": build_cells(),
        "curve_V": [CURVE_SPAN_V[0], KEEP_EVERY * features.config.GRID_STEP_V],
        "windows": {
            c: v["window_V"] if "window_V" in v else v["key"][:2] for c, v in r["soh_nested_m3"]["choices"].items()
        },
        "n_checkpoints": r["n_checkpoints"],
        "nominal_capacity_mAh": r["nominal_capacity_mAh"],
        "rmse": {"model": nested["pooled"]["rmse_pp"], "baseline": base["pooled"]["rmse_pp"]},
        "mae_model": nested["pooled"]["mae_pp"],
        "rmse_by_cell": {
            c: {"model": nested["per_cell"][c]["rmse_pp"], "baseline": base["per_cell"][c]["rmse_pp"]}
            for c in nested["per_cell"]
        },
        "rul": rul,
        "rul_mae": mae,
        "transfer": {
            "own": one["pooled"]["nested_ridge"]["rmse_pp"],
            "baseline": one["pooled"]["cycle_number_linear"]["rmse_pp"],
            "from_oxford": two["pooled"]["zero_shot_2a"]["rmse_pp"],
            "ratio": two["R"],
            "limit": LIMIT,
            "n_cycles": one["n_cycles"],
            "rate_matched": rate["main"]["initial"]["2a"]["pooled"]["C"]["rmse_pp"],
            "rate_only": rate["control"]["initial"]["2a"]["K"],
            "verdict_own": one["verdict"]["verdict"],
            "verdict_from_oxford": t["test2"]["initial"]["verdict"]["verdict"],
            "verdict_rate": rate["verdict_main"]["verdict"],
        },
        "uses": build_uses(),
        "failing_pairs": failing_pairs(),
        "sources": {
            "soh": "data/processed/results.json (scripts/run_pipeline.py)",
            "transfer": "data/processed/calce_cs2/cs2_transfer_summary.json and cs2_charge_rate_summary.json (scripts/run_cs2_transfer.py, run_cs2_charge_rate.py)",
            "uses": "data/processed/xjtu/xjtu_summary.json, xjtu_followup.json and xjtu_relative.json (scripts/run_xjtu_tests.py, run_xjtu_followup.py, run_xjtu_relative.py)",
        },
    }


def check(b: dict) -> None:
    """Stop if the data no longer supports a sentence written in demo/index.html or demo/demo.js."""
    error = {(m["history"], m["method"], m["horizon_cycles"]): m["mae_cycles"] for m in b["rul_mae"]}
    t = b["transfer"]
    other, fail = [o for u in b["uses"] for o in u["other"]], b["failing_pairs"]
    worst = {k: max(o[k]["rmse"] for o in other) for k in ("fixed", "moving")}
    share = sorted(b["rmse_by_cell"][c["cell"]]["model"] ** 2 * len(c["cycle"]) for c in b["cells"])
    claims = {
        "the charge curve more than halves the error": b["rmse"]["model"] < 0.5 * b["rmse"]["baseline"],
        "most of the remaining error sits in two cells": sum(share[-2:]) > 0.5 * sum(share),
        "seeing more of the life does not improve the forecast": error["estimated", METHODS[0], 3000]
        >= error["estimated", METHODS[0], 1000],
        "the curve forecast beats the straight line at every origin": all(
            error[h, METHODS[0], n] < error[h, METHODS[1], n] for h, _, n in error
        ),
        "the method works on the second battery type": t["verdict_own"] == "works" and t["own"] < t["baseline"],
        "the trained model does not transfer": t["verdict_from_oxford"] == "does not transfer"
        and t["from_oxford"] > t["baseline"],
        "charging speed does not explain it": t["verdict_rate"] == "not explained by charge rate"
        and t["rate_matched"] > t["from_oxford"],
        "the method works for every use": all(u["works"] == "works" for u in b["uses"]),
        "with fixed voltages a model from another use fails in most cases": len(set(fail["fixed"])) == 1
        and fail["fixed"][0] > fail["pairs"] / 2,
        "moving the voltages gives fewer failures in every case, but never none": 0 < min(fail["moving"])
        and max(fail["moving"]) < min(fail["fixed"]),
        "moving the voltages more than halves the largest error": worst["moving"] < 0.5 * worst["fixed"],
    }
    false = [text for text, holds in claims.items() if not holds]
    if false:
        raise ValueError(f"the demo text no longer matches the data: {false}")


def main() -> None:
    data = build()
    check(data)
    text = f"{HEADER}\nwindow.BATTERY = {json.dumps(data, separators=(',', ':'))};\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {OUT.relative_to(ROOT)}, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
