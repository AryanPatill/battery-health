"""Does charge rate explain the failed Oxford-to-CS2 transfer? As fixed in docs/cs2_charge_rate_design.md (0dc45bc).

Run from the project root, after scripts/run_cs2_transfer.py:
    .venv/Scripts/python.exe -I scripts/run_cs2_charge_rate.py
Writes data/processed/calce_cs2/cs2_charge_rate_summary.json, docs/cs2_charge_rate_results.md and
figures/cs2_charge_rate.png.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -I leaves the project root off sys.path
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one maths thread per worker process

import numpy as np
import pandas as pd

from scripts.run_cs2_transfer import (
    ARBIN,
    GREY,
    LABELS,
    OKABE_ITO,
    OUT_DIR,
    ZS_COLUMNS,
    ZS_DELTA_COLUMNS,
    _errorbar,
    add_start_of_life_deltas,
    check_oxford_sha,
    curves_for,
    group_metrics,
    jsonable,
    load_cs2,
    load_oxford,
    per_cell_metrics,
    plt,
    prepare_zero_shot,
    ratio_with_ci,
    relative_features,
    sse_arrays,
    zs_tables,
)
from src.battery import config
from src.battery.features import FEATURE_COLUMNS, build_features
from src.battery.models import TARGET, error_metrics, predict_ridge
from src.battery.transfer import (
    cell_bootstrap_ci,
    cross_curve_loco,
    decide_charge_rate,
    decide_rate_control,
    excess_error_share,
    peak_voltage,
    resolve,
    zero_shot,
)

DOC_PATH = config.PROJECT_ROOT / "docs" / "cs2_charge_rate_results.md"
FIGURE_PATH = config.FIGURES_DIR / "cs2_charge_rate.png"
VARIANTS = {"2a": ZS_COLUMNS, "2b": ZS_DELTA_COLUMNS}
ALPHAS = config.RIDGE_ALPHAS_M3
ARMS = {
    "W": "W: trained on CS2 (0.5C)",
    "P": "P: trained on Oxford slow charge (about C/18)",
    "C": "C: trained on Oxford 1C charge",
    "C_at_P": "C at arm P's configuration",
}
READING = {
    ("charge rate explains the failure", True): "Rate is the likely cause.",
    ("charge rate explains part of the failure", True): "Rate matters, and something else does too.",
    ("not explained by charge rate", True): "A rate change can break the model, but matching it more closely does not "
    "repair this transfer.",
    ("charge rate explains the failure", False): "The two disagree; no cause is named.",
    ("charge rate explains part of the failure", False): "The two disagree; no cause is named.",
    ("not explained by charge rate", False): "Cell type or another difference is more likely than rate.",
}


def load_oxford_1c() -> pd.DataFrame:
    curves = pd.read_parquet(
        config.PROCESSED_DIR / "curves.parquet",
        filters=[("curve_type", "==", "C1ch")],
        columns=["cell", "cycle_number", "voltage_V", "charge_mAh", "temperature_degC"],
    )
    # build_features accepts only curves named OCVch; the 1C charge plays that role here, as the CS2 charge does.
    return curves.assign(cell=curves["cell"].astype(str), curve_type="OCVch")


def oxford_features(curves: pd.DataFrame, pairs: list[tuple[float, float]]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Peak-relative features of all Oxford checkpoints, with each cell's cycle-0 peak as the reference."""
    v_ref = {
        cell: peak_voltage(
            c["voltage_V"].to_numpy(np.float64), c["charge_mAh"].to_numpy(np.float64), config.OXFORD_PEAK_SEARCH_V
        )
        for cell, c in curves[curves["cycle_number"] == 0].groupby("cell")
    }
    parts = [
        relative_features(curves[curves["cell"] == cell], cell, v, pairs, config.NOMINAL_CAPACITY_mAh)
        for cell, v in v_ref.items()
    ]
    return add_start_of_life_deltas(pd.concat(parts, ignore_index=True), {cell: [0] for cell in v_ref}), v_ref


def within_cs2(cc: pd.DataFrame, eval_cycles: pd.DataFrame, label: str, choices: dict) -> pd.DataFrame:
    """Arm W: test 1's nested predictions, refitted from the recorded choice of each fold."""
    labels = eval_cycles[["cell", "cycle_number"]].assign(soh_percent=eval_cycles[label])
    curves, parts = curves_for(cc, eval_cycles), []
    tables = {
        key: labels.merge(
            build_features(curves, [key[:2]], [key[2]]), on=["cell", "cycle_number"], validate="one_to_one"
        )
        for key in {tuple(c["key"]) for c in choices.values()}
    }
    for cell, choice in choices.items():
        table = tables[tuple(choice["key"])]
        train, test = table[table["cell"] != cell], table[table["cell"] == cell]
        parts.append(
            test[["cell", "cycle_number", TARGET]].assign(
                W=predict_ridge(train, test, FEATURE_COLUMNS, choice["alpha"])
            )
        )
    return pd.concat(parts, ignore_index=True)


def require_equal(name: str, value: float, recorded: float) -> None:
    if not np.isclose(value, recorded, rtol=1e-9, atol=0):
        raise RuntimeError(f"{name}: {value} does not reproduce the recorded {recorded}")


def compare_arms(ox_slow: dict, ox_1c: dict, cs2_tables: dict, within: pd.DataFrame, columns: list[str]) -> dict:
    scored, choices = within, {}
    for arm, tables in (("P", ox_slow), ("C", ox_1c)):
        estimate, choices[arm] = zero_shot(tables, cs2_tables, columns, ALPHAS)
        scored = scored.merge(
            estimate.rename(columns={"estimate": arm}), on=["cell", "cycle_number"], validate="one_to_one"
        )
    key, alpha = tuple(choices["P"]["key"]), choices["P"]["alpha"]
    fixed = cs2_tables[key][["cell", "cycle_number"]].assign(
        C_at_P=predict_ridge(ox_1c[key], cs2_tables[key], columns, alpha)
    )
    scored = scored.merge(fixed, on=["cell", "cycle_number"], validate="one_to_one")
    if len(scored) != len(within):
        raise ValueError(f"{len(within) - len(scored)} evaluation cycles have no zero-shot estimate")
    pc, wc = sse_arrays(scored, "P", "C"), sse_arrays(scored, "W", "C")
    arrays = {"sse_p": pc["sse_num"], "sse_c": pc["sse_den"], "sse_w": wc["sse_num"], "n": pc["n_num"]}
    return {
        "choices": choices,
        "n_cycles": len(scored),
        "predictions": scored,
        "pooled": {a: error_metrics(scored[TARGET], scored[a]) for a in ARMS},
        "per_cell": {a: per_cell_metrics(scored, a) for a in ARMS},
        "per_rate_group": group_metrics(scored, list(ARMS)),
        "R_P": ratio_with_ci(scored, "P", "W"),
        "R_C": ratio_with_ci(scored, "C", "W"),
        "C_over_P": ratio_with_ci(scored, "C", "P"),
        "E": {"value": excess_error_share(arrays), "ci": cell_bootstrap_ci(excess_error_share, arrays)},
    }


def control_result(cross: tuple, same: tuple) -> dict:
    frame = (
        cross[0]
        .rename(columns={"estimate": "cross"})
        .merge(
            same[0].rename(columns={"estimate": "same"}).drop(columns=TARGET),
            on=["cell", "cycle_number"],
            validate="one_to_one",
        )
    )
    return {
        "n_checkpoints": len(frame),
        "choices": {"cross": cross[1], "same": same[1]},
        "pooled": {a: error_metrics(frame[TARGET], frame[a]) for a in ("cross", "same")},
        "per_cell": {a: per_cell_metrics(frame, a) for a in ("cross", "same")},
        "K": ratio_with_ci(frame, "cross", "same"),
    }


def plot(main: dict, control: dict, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [2, 1]})
    styles = {"W": (OKABE_ITO["blue"], "o"), "P": (OKABE_ITO["orange"], "s"), "C": (OKABE_ITO["green"], "^")}
    for i, (arm, (colour, marker)) in enumerate(styles.items()):
        left.plot(
            np.arange(len(ARBIN)) + (i - 1) * 0.15,
            [main["per_cell"][arm][c]["bias_pp"] for c in ARBIN],
            marker,
            color=colour,
            markersize=9,
            linestyle="none",
            label=ARMS[arm],
        )
    left.axhline(0, color=GREY, linewidth=1)
    left.set_xticks(range(len(ARBIN)), ARBIN)
    left.set_ylabel("Mean error, estimate minus measured (pp SOH)")
    left.set_title("Bias on each CS2 cell")
    left.legend(frameon=False, loc="best")
    for x, (item, colour, marker) in enumerate(
        (
            (main["R_P"], OKABE_ITO["orange"], "s"),
            (main["R_C"], OKABE_ITO["green"], "^"),
            (control["K"], OKABE_ITO["purple"], "D"),
        )
    ):
        _errorbar(right, x, item["value"], item["ci"], colour, marker)
    right.axhline(
        config.TRANSFER_FACTOR_F, color=OKABE_ITO["black"], linestyle="--", label=f"Limit {config.TRANSFER_FACTOR_F}"
    )
    right.set_xticks(range(3), ["P / W\n(slow to CS2)", "C / W\n(1C to CS2)", "K, control\n(Oxford slow to 1C)"])
    right.set_xlim(-0.5, 2.5)
    right.set_ylabel("RMSE ratio to the matched-curve model")
    right.set_title("Error ratios, 95 % cell bootstrap")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(s: dict) -> str:
    def ci(x: dict) -> str:
        return f"{x['value']:.2f} ({x['ci'][0]:.2f} to {x['ci'][1]:.2f})"

    def tag(v: dict) -> str:
        return v["verdict"] + (f" (unresolved: {', '.join(v['straddling_criteria'])})" if v["unresolved"] else "")

    m, k = s["main"]["initial"]["2a"], s["control"]["initial"]["2a"]
    p, b = m["pooled"], s["main"]["initial"]["2b"]

    def spread(metrics: dict) -> float:
        return float(np.sqrt(metrics["rmse_pp"] ** 2 - metrics["bias_pp"] ** 2))

    def excess(arm: str) -> float:
        return (p[arm]["rmse_pp"] - p["W"]["rmse_pp"]) / (p["P"]["rmse_pp"] - p["W"]["rmse_pp"])

    flips = np.sign(p["P"]["bias_pp"]) != np.sign(p["C"]["bias_pp"])
    lines = [
        "# Does charge rate explain the failed Oxford-to-CS2 transfer? Results",
        "",
        "Generated by `scripts/run_cs2_charge_rate.py`. Design: `docs/cs2_charge_rate_design.md`, commit 0dc45bc, fixed",
        "before any model on Oxford 1C features. Intervals are 95 % cell bootstraps. pp = percentage points of SOH.",
        "",
        "## Summary",
        "",
        f"- **Main verdict: {tag(s['verdict_main'])}.** Training on Oxford's 1C charge instead of its slow charge changes the "
        f"RMSE on CS2 from {p['P']['rmse_pp']:.2f} to {p['C']['rmse_pp']:.2f} pp. The within-CS2 model has {p['W']['rmse_pp']:.2f} pp. "
        f"R_C = {ci(m['R_C'])}, limit {config.TRANSFER_FACTOR_F}. Share of the excess error left, E = {ci(m['E'])}, "
        f"limit {config.EXCESS_ERROR_SHARE_MAX}.",
        f"- **The increase comes from the configuration, not from the 1C curves.** With arm P's configuration, 1C training gives "
        f"{p['C_at_P']['rmse_pp']:.2f} pp, close to arm P's {p['P']['rmse_pp']:.2f} pp. The share of excess error left is then "
        f"{excess('C_at_P'):.2f}, so the verdict would be the same.",
        f"- **Control verdict: {tag(s['verdict_control'])}.** On the same Oxford cells, a model trained on slow charges and applied "
        f"to 1C charges has {k['pooled']['cross']['rmse_pp']:.2f} pp RMSE (bias {k['pooled']['cross']['bias_pp']:+.2f} pp), against "
        f"{k['pooled']['same']['rmse_pp']:.2f} pp when trained on 1C. K = {ci(k['K'])}. K is not an estimate of the rate effect on "
        "CS2, for two reasons: the control's rate step is about 18x (C/18 to 1C), against about 9x for CS2 (C/18 to 0.5C); and "
        "its 1C features come from the same checkpoint test as the 1C capacity label, which favours the model trained on 1C.",
        f"- **Reading fixed in the design for this pair:** {s['reading']}",
        f"- The bias on CS2 goes from {p['P']['bias_pp']:+.2f} pp (slow) to {p['C']['bias_pp']:+.2f} pp (1C), so it "
        f"{'changes' if flips else 'does not change'} sign. This decides nothing.",
        f"- **Secondary result that points the other way (no verdict, by design):** with start-of-life referencing (2b), 1C "
        f"training takes the RMSE on CS2 from {b['pooled']['P']['rmse_pp']:.2f} to {b['pooled']['C']['rmse_pp']:.2f} pp. "
        f"RMSE(C) / RMSE(P) = {ci(b['C_over_P'])}, R_C = {ci(b['R_C'])}, E = {ci(b['E'])}. "
        f"The R_C interval contains the {config.TRANSFER_FACTOR_F} limit, so whether 2b transfers with 1C training is open. If the main "
        f"rules were applied to 2b, they would give '{decide_charge_rate([c['value'] <= t for c, t in ((b['R_C'], config.TRANSFER_FACTOR_F), (b['E'], config.EXCESS_ERROR_SHARE_MAX))])}', "
        "unresolved.",
        "- Not shown by this test: the rates still differ (1C against 0.5C); polarisation also depends on resistance and "
        "temperature, and CS2 records no temperature; the match between the two main peaks is an unverified assumption.",
        "",
        "![Charge-rate test](../figures/cs2_charge_rate.png)",
        "",
        "## CS2 arms",
        "",
    ]
    for label in LABELS:
        for variant in VARIANTS:
            r = s["main"][label][variant]
            deciding = " (deciding)" if (label, variant) == ("initial", "2a") else ""
            lines += [
                f"### Variant {variant}, SOH relative to {label} capacity{deciding}",
                "",
                "| Arm | RMSE (pp) | Bias (pp) | "
                + " | ".join(f"{c} RMSE / bias" for c in ARBIN)
                + " | 0.5C group RMSE | 1C group RMSE |",
                "|---" * (5 + len(ARBIN)) + "|",
            ]
            for arm, name in ARMS.items():
                cells = " | ".join(
                    f"{r['per_cell'][arm][c]['rmse_pp']:.2f} / {r['per_cell'][arm][c]['bias_pp']:+.2f}" for c in ARBIN
                )
                lines.append(
                    f"| {name} | {r['pooled'][arm]['rmse_pp']:.3f} | {r['pooled'][arm]['bias_pp']:+.2f} | {cells} | "
                    f"{r['per_rate_group']['0.5C'][arm]['rmse_pp']:.2f} | {r['per_rate_group']['1C'][arm]['rmse_pp']:.2f} |"
                )
            chosen = "; ".join(
                f"{a}: d_lo {c['key'][0]:.2f} V, d_hi {c['key'][1]:.2f} V, {c['key'][2]} points, alpha {c['alpha']:g}, "
                f"Oxford leave-one-cell-out RMSE {c['oxford_loco_rmse_pp']:.2f} pp"
                for a, c in r["choices"].items()
            )
            lines += [
                "",
                f"R_P = {ci(r['R_P'])}; R_C = {ci(r['R_C'])}; RMSE(C) / RMSE(P) = {ci(r['C_over_P'])}; E = {ci(r['E'])}. "
                f"{r['n_cycles']} cycles. Chosen on Oxford only: {chosen}.",
                "",
            ]
    lines += [
        "## Observation made after seeing the results",
        "",
        f"In variant 2a, arm C's error on CS2 is almost all a constant offset: bias {p['C']['bias_pp']:+.2f} pp, and "
        f"{spread(p['C']):.2f} pp of spread around it. Arm P has a bias of {p['P']['bias_pp']:+.2f} pp and {spread(p['P']):.2f} pp of "
        f"spread. With arm P's configuration, 1C training has a bias of {p['C_at_P']['bias_pp']:+.2f} pp and {spread(p['C_at_P']):.2f} pp of "
        "spread, so the larger offset comes from the configuration, while the smaller spread appears in both. Variant 2b removes a cell's start-of-life "
        "offset without using a CS2 label, which fits its improvement under 1C training. This suggests two separate problems, "
        "an offset between the cell types and a rate effect on how the features change with ageing. "
        f"Against this idea, 2b makes the slow-charge model worse ({p['P']['rmse_pp']:.2f} to {b['pooled']['P']['rmse_pp']:.2f} pp). The idea was not fixed in "
        "advance, so it is an idea to test on other cells, not a finding.",
        "",
    ]
    lines += [
        "## Control: Oxford cells, slow charge to 1C charge",
        "",
        "| Label | Variant | Trained slow, applied to 1C: RMSE / bias (pp) | Trained and applied at 1C: RMSE / bias (pp) | K |",
        "|---|---|---|---|---|",
    ]
    for label in LABELS:
        for variant in VARIANTS:
            r = s["control"][label][variant]
            a, b = r["pooled"]["cross"], r["pooled"]["same"]
            lines.append(
                f"| {label} | {variant} | {a['rmse_pp']:.3f} / {a['bias_pp']:+.2f} | {b['rmse_pp']:.3f} / {b['bias_pp']:+.2f} | {ci(r['K'])} |"
            )
    lines += [
        "",
        f"Leave-one-cell-out over 8 cells, {k['n_checkpoints']} checkpoints. The first row decides.",
        "",
        "| Cell | Trained slow, applied to 1C: RMSE / bias (pp) | Trained and applied at 1C: RMSE / bias (pp) |",
        "|---|---|---|",
    ]
    lines += [
        f"| {c} | {a['rmse_pp']:.2f} / {a['bias_pp']:+.2f} | {k['per_cell']['same'][c]['rmse_pp']:.2f} / "
        f"{k['per_cell']['same'][c]['bias_pp']:+.2f} |"
        for c, a in k["per_cell"]["cross"].items()
    ]
    lines += [
        "",
        "## Checks",
        "",
        "- Arms W and P reproduce the RMSE recorded in `cs2_transfer_summary.json` for both labels and both variants.",
        f"- Oxford baseline files: {s['oxford_sha_check']}.",
        "- Start-of-life peak, Oxford 1C: "
        + ", ".join(f"{c} {v:.3f} V" for c, v in s["v_ref_oxford_1c_V"].items())
        + ".",
        "- Deviations from the design: none. Additions not in the design: the ratio RMSE(C) / RMSE(P) with its interval, and the "
        "observation made after seeing the results. Neither decides a verdict.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    check_oxford_sha()
    recorded = json.loads((OUT_DIR / "cs2_transfer_summary.json").read_text())
    kept, in_range, cc = load_cs2()
    ox_checkpoints, ox_slow_curves = load_oxford()
    lo, hi = config.CS2_EVAL_SPAN_V
    eval_cycles = in_range[in_range["cell"].isin(ARBIN) & (in_range["cc_start_V"] <= lo) & (in_range["cc_end_V"] >= hi)]
    zs = prepare_zero_shot(kept, in_range, cc, ox_checkpoints, ox_slow_curves)
    features_1c, v_ref_1c = oxford_features(load_oxford_1c(), zs["pairs"])
    cs2_tables = zs_tables(zs["cs2"], None)

    main_results, control_results, jobs = {}, {}, {}
    with ProcessPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) - 2))) as pool:
        for label, column in LABELS.items():
            labels_ox = ox_checkpoints[["cell", "cycle_number"]].assign(soh_percent=ox_checkpoints[column])
            slow, fast = zs_tables(zs["oxford"], labels_ox), zs_tables(features_1c, labels_ox)
            within = within_cs2(cc, eval_cycles, column, recorded["test1"][label]["choices"])
            require_equal(
                f"arm W, {label}",
                error_metrics(within[TARGET], within["W"])["rmse_pp"],
                recorded["test1"][label]["pooled"]["nested_ridge"]["rmse_pp"],
            )
            for variant, columns in VARIANTS.items():
                jobs[label, variant] = (
                    pool.submit(compare_arms, slow, fast, cs2_tables, within, columns),
                    pool.submit(cross_curve_loco, slow, fast, columns, ALPHAS),
                    pool.submit(cross_curve_loco, fast, fast, columns, ALPHAS),
                )
        for (label, variant), (arms, cross, same) in jobs.items():
            result = arms.result()
            require_equal(
                f"arm P, {label} {variant}",
                result["pooled"]["P"]["rmse_pp"],
                recorded["test2"][label][variant]["pooled"][f"zero_shot_{variant}"]["rmse_pp"],
            )
            main_results.setdefault(label, {})[variant] = result
            control_results.setdefault(label, {})[variant] = control_result(cross.result(), same.result())

    m, k = main_results["initial"]["2a"], control_results["initial"]["2a"]
    limit = {"threshold": config.TRANSFER_FACTOR_F, "strict": False}
    verdict_main = resolve(
        decide_charge_rate,
        [
            {"name": "R_C", **m["R_C"], **limit},
            {"name": "E", **m["E"], "threshold": config.EXCESS_ERROR_SHARE_MAX, "strict": False},
        ],
    )
    verdict_control = resolve(decide_rate_control, [{"name": "K", **k["K"], **limit}])
    config.FIGURES_DIR.mkdir(exist_ok=True)
    plot(m, k, FIGURE_PATH)
    summary = jsonable(
        {
            "design": "docs/cs2_charge_rate_design.md, commit 0dc45bc",
            "main": main_results,
            "control": control_results,
            "verdict_main": verdict_main,
            "verdict_control": verdict_control,
            "reading": READING[verdict_main["verdict"], not verdict_control["criteria"][0]["passed"]],
            "v_ref_oxford_1c_V": v_ref_1c,
            "oxford_sha_check": check_oxford_sha(),
        }
    )
    path = OUT_DIR / "cs2_charge_rate_summary.json"
    path.write_text(json.dumps(summary, indent=2))
    DOC_PATH.write_text(markdown(json.loads(path.read_text())))
    print(f"main: {verdict_main['verdict']} (unresolved: {verdict_main['unresolved']})")
    print(f"control: {verdict_control['verdict']} (unresolved: {verdict_control['unresolved']})")


if __name__ == "__main__":
    main()
