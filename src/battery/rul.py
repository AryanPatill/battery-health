"""Remaining-useful-life forecasts: cycle at which SOH first falls below an end-of-life threshold."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Kernel, WhiteKernel

from src.battery import config


def eol_bracket(
    cycle_number: np.ndarray, soh_percent: np.ndarray, threshold_percent: float
) -> tuple[float, float] | None:
    """(last checkpoint before the first one below the threshold, first one below); None if never below."""
    below = np.flatnonzero(np.asarray(soh_percent) < threshold_percent)
    if below.size == 0:
        return None
    i = below[0]
    return float(cycle_number[max(i - 1, 0)]), float(cycle_number[i])


def eol_crossing_cycle(cycle_number: np.ndarray, soh_percent: np.ndarray, threshold_percent: float) -> float | None:
    """First cycle where SOH falls below the threshold, linearly interpolated; None if never (censored)."""
    below = np.flatnonzero(np.asarray(soh_percent) < threshold_percent)
    if below.size == 0:
        return None
    i = below[0]
    if i == 0:
        return float(cycle_number[0])
    c0, c1 = cycle_number[i - 1], cycle_number[i]
    s0, s1 = soh_percent[i - 1], soh_percent[i]
    # Linear between checkpoints: where they are more than 100 cycles apart, or SOH steps sharply,
    # the true crossing can lie anywhere in the bracket; eol_bracket reports it.
    return float(c0 + (s0 - threshold_percent) * (c1 - c0) / (s0 - s1))


def linear_extrapolation_eol(cycle_number: np.ndarray, soh_percent: np.ndarray, threshold_percent: float) -> float:
    """Baseline: straight line through the cell's own SOH history; inf if SOH is not falling."""
    slope, intercept = np.polyfit(cycle_number, soh_percent, 1)
    return float((threshold_percent - intercept) / slope) if slope < 0 else np.inf


def fade_fraction(cycle_number: np.ndarray, soh_percent: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """(cycles > 0, initial SOH, fade = 1 - SOH / initial SOH) for a history that starts at cycle 0."""
    if cycle_number[0] != 0:
        raise ValueError("history must start at cycle 0 to define the initial SOH")
    initial_soh = float(soh_percent[0])
    return cycle_number[1:].astype(float), initial_soh, 1.0 - soh_percent[1:] / initial_soh


def fit_power_law(cycle_number: np.ndarray, soh_percent: np.ndarray) -> tuple[float, float]:
    """Least-squares (a, b) of fade = a * n**b; fade is relative to the cell's own initial SOH."""
    n, _, fade = fade_fraction(cycle_number, soh_percent)
    (a, b), _ = curve_fit(lambda x, a, b: a * x**b, n, fade, p0=(1e-3, 0.7), bounds=([0.0, 0.0], [np.inf, 3.0]))
    return float(a), float(b)


def population_prior_b(train_checkpoints: pd.DataFrame) -> tuple[float, float]:
    """Mean and standard deviation of the exponent b over the training cells' full histories."""
    exponents = [
        fit_power_law(g["cycle_number"].to_numpy(), g["soh_percent"].to_numpy())[1]
        for _, g in train_checkpoints.groupby("cell", observed=True)
    ]
    return float(np.mean(exponents)), float(np.std(exponents, ddof=1))


def power_law_draws(
    cycle_number: np.ndarray,
    soh_percent: np.ndarray,
    b_mean: float,
    b_sd: float,
    rng: np.random.Generator,
    n_draws: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Monte Carlo (a, b) draws: b from the population prior, a refitted on a case bootstrap of the early data.

    The cycle-0 SOH is the fixed reference for fade and is not resampled (a single point cannot be
    bootstrapped), so the draws do not include measurement noise in the initial SOH.
    """
    n, initial_soh, fade = fade_fraction(cycle_number, soh_percent)
    b = rng.normal(b_mean, b_sd, n_draws)
    resample = rng.integers(0, n.size, size=(n_draws, n.size))
    n_pow_b = n[resample] ** b[:, None]
    # With b fixed, fade = a * n**b is linear in a, so least squares has a closed form.
    a = np.sum(fade[resample] * n_pow_b, axis=1) / np.sum(n_pow_b**2, axis=1)
    return a, b, initial_soh


def sqrt_linear_coefficients(cycle_number: np.ndarray, soh_percent: np.ndarray) -> tuple[float, float]:
    """Least-squares (a, c) of fade = a * sqrt(n) + c * n over a full history."""
    n, _, fade = fade_fraction(cycle_number, soh_percent)
    (a, c), *_ = np.linalg.lstsq(np.column_stack([np.sqrt(n), n]), fade, rcond=None)
    return float(a), float(c)


def residual_gp_kernel(train_checkpoints: pd.DataFrame, horizon_cycles: float) -> Kernel:
    """GP kernel for residuals of the kind model (c) sees on a held-out cell at this forecast origin.

    For each training cell the residuals are taken the way (c) takes them: b is the mean exponent of
    the other training cells (the prior mean), a is refitted on that cell's checkpoints up to the
    horizon only, and residuals are measured at those checkpoints. (c) does this per bootstrap draw;
    the kernel uses the single full-sample fit. Hyperparameters maximise the summed log marginal
    likelihood over the training cells (one independent GP per cell); the held-out cell is never used.
    """
    kernel = ConstantKernel(0.1, (1e-4, 1e2)) * RBF(1000.0, (100.0, 1e5)) + WhiteKernel(0.01, (1e-6, 1e1))
    groups = dict(list(train_checkpoints.groupby("cell", observed=True)))
    exponents = {
        cell: fit_power_law(g["cycle_number"].to_numpy(), g["soh_percent"].to_numpy())[1] for cell, g in groups.items()
    }
    gps = []
    for cell, group in groups.items():
        b = np.mean([e for other, e in exponents.items() if other != cell])
        early = group[group["cycle_number"] <= horizon_cycles]
        n, initial_soh, fade = fade_fraction(early["cycle_number"].to_numpy(), early["soh_percent"].to_numpy())
        a = np.sum(fade * n**b) / np.sum(n ** (2 * b))  # closed form, as in power_law_draws
        residual = early["soh_percent"].to_numpy()[1:] - initial_soh * (1.0 - a * n**b)
        gps.append(GaussianProcessRegressor(kernel, optimizer=None).fit(n[:, None], residual))

    def negative_log_likelihood(theta: np.ndarray) -> tuple[float, np.ndarray]:
        values = [gp.log_marginal_likelihood(theta, eval_gradient=True) for gp in gps]
        return -sum(v for v, _ in values), -sum(g for _, g in values)

    result = minimize(negative_log_likelihood, kernel.theta, jac=True, method="L-BFGS-B", bounds=kernel.bounds)
    return kernel.clone_with_theta(result.x)


@dataclass(frozen=True)
class FoldPrior:
    """Everything a forecaster borrows from the 7 training cells of one outer fold."""

    b_mean: float
    b_sd: float
    c_mean: float
    c_sd: float
    gp_kernel: Kernel


def fit_fold_prior(train_checkpoints: pd.DataFrame, horizon_cycles: float) -> FoldPrior:
    """Priors from the training cells' full histories; the GP kernel also depends on the forecast origin."""
    b_mean, b_sd = population_prior_b(train_checkpoints)
    linear_terms = [
        sqrt_linear_coefficients(g["cycle_number"].to_numpy(), g["soh_percent"].to_numpy())[1]
        for _, g in train_checkpoints.groupby("cell", observed=True)
    ]
    return FoldPrior(
        b_mean,
        b_sd,
        float(np.mean(linear_terms)),
        float(np.std(linear_terms, ddof=1)),
        residual_gp_kernel(train_checkpoints, horizon_cycles),
    )


def _power_law_on_grid(a: np.ndarray, b: np.ndarray, initial_soh: float, grid: np.ndarray) -> np.ndarray:
    # A draw with b <= 0 is clipped to a nearly flat curve rather than dividing by zero at cycle 0.
    return initial_soh * (1.0 - a[:, None] * grid[None, :] ** np.maximum(b, 1e-6)[:, None])


def power_law_curves(
    cycles: np.ndarray, soh: np.ndarray, prior: FoldPrior, rng: np.random.Generator, n_draws: int, grid: np.ndarray
) -> np.ndarray:
    """(a) Power law, b from the population prior, a on a case bootstrap of the early checkpoints."""
    a, b, initial_soh = power_law_draws(cycles, soh, prior.b_mean, prior.b_sd, rng, n_draws)
    return _power_law_on_grid(a, b, initial_soh, grid)


def sqrt_linear_curves(
    cycles: np.ndarray, soh: np.ndarray, prior: FoldPrior, rng: np.random.Generator, n_draws: int, grid: np.ndarray
) -> np.ndarray:
    """(b) fade = a*sqrt(n) + c*n: c from the population prior, a on a case bootstrap of the early checkpoints.

    The exponent is fixed at 0.5 because with a free exponent the bounded (c >= 0) linear term fitted
    to zero in 6 of the 8 cells, which would make this model the same as (a).
    """
    n, initial_soh, fade = fade_fraction(cycles, soh)
    c = rng.normal(prior.c_mean, prior.c_sd, n_draws)
    resample = rng.integers(0, n.size, size=(n_draws, n.size))
    root_n = np.sqrt(n[resample])
    # With c fixed, fade - c*n = a*sqrt(n) is linear in a, so least squares has a closed form.
    a = np.sum((fade[resample] - c[:, None] * n[resample]) * root_n, axis=1) / np.sum(root_n**2, axis=1)
    return initial_soh * (1.0 - a[:, None] * np.sqrt(grid)[None, :] - c[:, None] * grid[None, :])


def power_law_gp_curves(
    cycles: np.ndarray, soh: np.ndarray, prior: FoldPrior, rng: np.random.Generator, n_draws: int, grid: np.ndarray
) -> np.ndarray:
    """(c) The draws of (a) plus a GP on each draw's residuals at the early checkpoints.

    The kernel is fixed (fitted on the training cells for this forecast origin); the GP is conditioned only on the held-out
    cell's checkpoints up to the forecast origin. Curves are latent SOH: the white-noise term is
    used in conditioning but not added to the forecast.
    """
    a, b, initial_soh = power_law_draws(cycles, soh, prior.b_mean, prior.b_sd, rng, n_draws)
    n = cycles[1:].astype(float)
    residual = soh[1:][None, :] - _power_law_on_grid(a, b, initial_soh, n)
    signal = prior.gp_kernel.k1
    grid_to_observed = signal(grid[:, None], n[:, None])
    weights = np.linalg.solve(prior.gp_kernel(n[:, None]), grid_to_observed.T).T
    mean = residual @ weights.T
    covariance = signal(grid[:, None]) - weights @ grid_to_observed.T
    # Eigen-decomposition with clipped eigenvalues: the RBF covariance on a fine grid is numerically
    # rank-deficient, which makes a Cholesky factorisation fail.
    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2)
    root = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
    samples = rng.standard_normal((n_draws, grid.size)) @ root.T
    return _power_law_on_grid(a, b, initial_soh, grid) + mean + samples


ForecastModel = Callable[[np.ndarray, np.ndarray, FoldPrior, np.random.Generator, int, np.ndarray], np.ndarray]
RUL_MODELS: dict[str, ForecastModel] = {
    "power_law_prior": power_law_curves,
    "sqrt_linear_prior": sqrt_linear_curves,
    "power_law_gp": power_law_gp_curves,
}


def forecast_grid(
    step_cycles: float = config.RUL_GRID_STEP_CYCLES, max_cycles: float = config.RUL_GRID_MAX_CYCLES
) -> np.ndarray:
    return np.arange(0.0, max_cycles + step_cycles / 2, step_cycles)


def eol_from_curves(grid: np.ndarray, curves: np.ndarray, threshold_percent: float, start_cycle: float) -> np.ndarray:
    """First crossing below the threshold at or after start_cycle, per curve; inf if none on the grid."""
    start = int(np.searchsorted(grid, start_cycle))
    below = curves[:, start:] < threshold_percent
    crossed = np.flatnonzero(below.any(axis=1))
    eol = np.full(len(curves), np.inf)
    i = start + below[crossed].argmax(axis=1)
    previous = np.maximum(i - 1, 0)
    s_prev, s_now = curves[crossed, previous], curves[crossed, i]
    interpolated = grid[previous] + (s_prev - threshold_percent) / (s_prev - s_now) * (grid[i] - grid[previous])
    # A curve already below the threshold at the forecast origin crosses there.
    eol[crossed] = np.where(i > start, interpolated, grid[i])
    return eol


def estimated_soh_history(held_out_predictions: pd.DataFrame, column: str) -> pd.DataFrame:
    """SOH history built from held-out predictions: each cell's values come from the fold that held it out."""
    history = held_out_predictions[["cell", "cycle_number", column]].rename(columns={column: "soh_percent"})
    return history.assign(cell=history["cell"].astype(str)).sort_values(["cell", "cycle_number"], ignore_index=True)


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _score(row: dict, predicted: float, actual: float | None, last_cycle: float) -> dict:
    row["predicted_eol_cycle"] = _finite_or_none(predicted)
    if actual is None:
        row["predicted_beyond_last_observed"] = bool(predicted > last_cycle)
        return row
    finite = bool(np.isfinite(predicted))
    row["abs_error_cycles"] = float(abs(predicted - actual)) if finite else None
    # Two denominators: the true EOL cycle, and the true remaining life after the forecast origin.
    row["abs_error_percent_of_eol"] = 100.0 * row["abs_error_cycles"] / actual if finite else None
    remaining = actual - row["horizon_cycles"]
    row["abs_error_percent_of_remaining"] = 100.0 * row["abs_error_cycles"] / remaining if finite else None
    return row


def _interval_fields(eol: np.ndarray, actual: float | None) -> dict:
    fields = {}
    for name, (low_pct, high_pct) in (
        ("interval", config.RUL_INTERVAL_PERCENTILES),
        ("interval50", config.RUL_INNER_INTERVAL_PERCENTILES),
    ):
        low, high = np.percentile(eol, [low_pct, high_pct], method="nearest")
        fields[f"{name}_low_cycle"], fields[f"{name}_high_cycle"] = _finite_or_none(low), _finite_or_none(high)
        if actual is not None:
            fields[f"{name}_covers_actual"] = bool(low <= actual <= high)
    return fields


def evaluate_rul(
    checkpoints: pd.DataFrame,
    history: pd.DataFrame | None = None,
    history_label: str = "measured",
    thresholds_percent: Sequence[float] = config.EOL_THRESHOLDS_PERCENT,
    horizons_cycles: Sequence[int] = config.FORECAST_HORIZONS_CYCLES,
    n_draws: int = config.RUL_N_DRAWS,
    seed: int = config.RANDOM_SEED,
    models: Mapping[str, ForecastModel] = RUL_MODELS,
    keep_curves_for: Sequence[str] = (),
    grid: np.ndarray | None = None,
    fit_prior: Callable[[pd.DataFrame, float], FoldPrior] = fit_fold_prior,
) -> tuple[list[dict], dict]:
    """Leave-one-cell-out RUL rows for the linear baseline and each model, plus forecast curves to plot.

    checkpoints (measured SOH) give the true EOL and the training-cell priors. history gives the
    held-out cell's SOH series that the forecasters see; by default it is the measured SOH.
    fit_prior receives the training cells only (the held-out cell is removed before the call).
    """
    history = checkpoints if history is None else history
    grid = forecast_grid() if grid is None else grid
    cells = sorted(checkpoints["cell"].unique(), key=str)
    rows, curves_kept = [], {}
    for cell_index, cell in enumerate(cells):
        train = checkpoints[checkpoints["cell"] != cell]
        truth = checkpoints[checkpoints["cell"] == cell].sort_values("cycle_number")
        true_cycles, true_soh = truth["cycle_number"].to_numpy(), truth["soh_percent"].to_numpy()
        seen = history[history["cell"].astype(str) == str(cell)].sort_values("cycle_number")
        cycles, soh = seen["cycle_number"].to_numpy(), seen["soh_percent"].to_numpy()
        for horizon in horizons_cycles:
            early = cycles <= horizon
            # Priors and GP kernel come from the other 7 cells only.
            prior = fit_prior(train, horizon)
            bases = {}
            for threshold in thresholds_percent:
                actual = eol_crossing_cycle(true_cycles, true_soh, threshold)
                if actual is not None and actual <= horizon:
                    raise ValueError(f"{cell} reaches {threshold} % before the forecast origin {horizon}")
                bracket = eol_bracket(true_cycles, true_soh, threshold)
                bases[threshold] = (
                    actual,
                    {
                        "history": history_label,
                        "cell": str(cell),
                        "horizon_cycles": int(horizon),
                        "threshold_percent": threshold,
                        "actual_eol_cycle": actual,
                        "censored": actual is None,
                        "eol_bracket_cycles": list(bracket) if bracket else None,
                        "eol_interpolated_across_gap": bool(
                            bracket and bracket[1] - bracket[0] > config.CHECKPOINT_SPACING_CYCLES
                        ),
                        "last_observed_cycle": int(true_cycles[-1]),
                        "n_checkpoints_used": int(early.sum()),
                    },
                )
                linear = linear_extrapolation_eol(cycles[early], soh[early], threshold)
                rows.append(
                    _score({**bases[threshold][1], "method": "linear_extrapolation"}, linear, actual, true_cycles[-1])
                )
            for name, model in models.items():
                # Same seed for every model, so (a) and (c) share their power-law draws.
                rng = np.random.default_rng([seed, cell_index, horizon])
                curves = model(cycles[early], soh[early], prior, rng, n_draws, grid)
                if str(cell) in keep_curves_for:
                    curves_kept[(str(cell), int(horizon), name)] = curves
                for threshold, (actual, base) in bases.items():
                    eol = eol_from_curves(grid, curves, threshold, horizon)
                    row = {**base, "method": name, **_interval_fields(eol, actual)}
                    rows.append(_score(row, np.percentile(eol, 50.0, method="nearest"), actual, true_cycles[-1]))
    return rows, curves_kept
