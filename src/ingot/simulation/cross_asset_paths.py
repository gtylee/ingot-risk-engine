"""Generic path generation for an ordered LGM/FX model and resolved stream."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log, sqrt
from typing import Iterator, Mapping

import numpy as np

from .cross_asset_equity import EquityLgmFactor
from .cross_asset_lgm import CrossAssetLgmSpec, cross_asset_transition
from .grid import SimulationGrid
from .lgm import LGM1F
from .sobol_bridge import SobolBridgeStream


# A local covariance error is measured relative to the two marginal
# variances, with a small global machine-roundoff floor for singular rows.
# The factor coordinates are never rotated or regularized.
_COVARIANCE_RECONSTRUCTION_RELATIVE_TOLERANCE = 1e-12
_COVARIANCE_RECONSTRUCTION_ROUNDOFF = 64.0 * np.finfo(float).eps


def _factor_reconstructs_covariance(factor: np.ndarray, covariance: np.ndarray) -> bool:
    """Verify an ordered factor without an absolute volatility-scale cutoff."""
    if factor.shape != covariance.shape or not np.isfinite(factor).all():
        return False
    scale = float(np.max(np.abs(covariance)))
    if scale == 0.0:
        return not np.any(factor)
    # Normalize first to avoid overflow in the product of marginal variances.
    # A zero/tiny marginal is held to the roundoff floor, not the relative
    # tolerance of the largest unrelated risk factor in the model.
    row_std = np.sqrt(np.maximum(np.diag(covariance), 0.0) / scale)
    tolerance = (_COVARIANCE_RECONSTRUCTION_RELATIVE_TOLERANCE
                 * np.outer(row_std, row_std) + _COVARIANCE_RECONSTRUCTION_ROUNDOFF)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        residual = np.abs(factor @ factor.T - covariance) / scale
    return bool(np.isfinite(residual).all() and np.all(residual <= tolerance))


def _native_ordered_covariance_factor(covariance: np.ndarray) -> np.ndarray:
    """Try the pinned QL implementation of ORE's unchanged ordered factor."""
    import QuantLib as ql

    size = covariance.shape[0]
    matrix = ql.Matrix(size, size)
    for i in range(size):
        for j in range(size):
            matrix[i][j] = float(covariance[i, j])
    native = ql.pseudoSqrt(matrix, ql.SalvagingAlgorithm.NoAlgorithm)
    result = np.array([[native[i][j] for j in range(size)] for i in range(size)], dtype=float)
    if np.any(np.triu(result, k=1)):
        raise ValueError("native covariance factor did not preserve ordered lower-triangular coordinates")
    return result


def _python_ordered_covariance_factor(matrix: np.ndarray) -> np.ndarray:
    """The original flexible ordered arithmetic, unchanged for valid factors."""
    size = matrix.shape[0]
    factor = np.zeros((size, size), dtype=float)
    zero_tolerance = (42.0 * np.finfo(float).eps) ** 2
    for i in range(size):
        for j in range(i, size):
            value = matrix[i, j]
            for k in range(i):
                value -= factor[i, k] * factor[j, k]
            if i == j:
                factor[i, i] = sqrt(max(value, 0.0))
            elif factor[i, i] == 0.0 or abs(factor[i, i]) < zero_tolerance:
                factor[j, i] = 0.0
            else:
                factor[j, i] = value / factor[i, i]
    return factor


def _ore_exact_covariance_factor(covariance: np.ndarray) -> np.ndarray:
    """Return QuantLib's flexible lower Cholesky factor used by pinned ORE.

    ``CrossAssetStateProcess::ExactDiscretization::diffusion`` calls
    ``pseudoSqrt(covariance, salvaging)``. The source XML default is
    ``SalvagingAlgorithm::None``; QuantLib implements that branch with
    ``CholeskyDecomposition(matrix, true)``. The flexible form preserves
    zero pivots in positive-semidefinite transitions and keeps the full
    ordered Brownian coordinate axis. Near-singular roundoff can make a
    nominally flexible factor materially inconsistent with its input. Keep
    the historical arithmetic exactly if it reconstructs the covariance;
    otherwise try the actual native ordered factor and verify it as well.
    Fail closed if neither works, rather than change the configured model.
    """
    matrix = np.asarray(covariance, dtype=float)
    if (matrix.ndim != 2 or not matrix.shape[0] or matrix.shape[0] != matrix.shape[1]
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, atol=1e-13, rtol=1e-13)):
        raise ValueError("ORE exact covariance factor requires a finite symmetric matrix")
    factor = _python_ordered_covariance_factor(matrix)
    if _factor_reconstructs_covariance(factor, matrix):
        return factor
    # Only the exceptional, invalid reconstruction enters QuantLib. Keep
    # the same full Brownian order and no salvaging/jitter. QL can also fail
    # on numerically degenerate inputs, so it is a verified fallback, not
    # an unconditional replacement of the configured native algorithm.
    try:
        native = _native_ordered_covariance_factor(matrix)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(
            "ORE ordered covariance reconstruction failed for singular or ill-conditioned covariance; "
            "native ordered fallback rejected the matrix"
        ) from exc
    if not _factor_reconstructs_covariance(native, matrix):
        raise ValueError(
            "ORE ordered covariance reconstruction failed for singular or ill-conditioned covariance; "
            "native ordered fallback also does not reconstruct the requested covariance"
        )
    return native


@dataclass(frozen=True, slots=True)
class CrossAssetPaths:
    """Immutable currency-keyed factor paths before scenario adaptation."""

    grid: SimulationGrid
    measure: str
    factor_order: tuple[str, ...]
    rate_states: tuple[tuple[str, np.ndarray], ...]
    fx_log_spots: tuple[tuple[str, np.ndarray], ...]
    path_ids: tuple[int, ...]
    stream_algorithm: str
    stream_seed: int
    equity_log_spots: tuple[tuple[str, np.ndarray], ...] = ()

    def __post_init__(self) -> None:
        n_dates, n_paths = len(self.grid.model_times), len(self.path_ids)
        rates = tuple(code for code, _ in self.rate_states)
        fx_pairs = tuple(pair for pair, _ in self.fx_log_spots)
        equities = tuple(name for name, _ in self.equity_log_spots)
        expected_factors = (tuple(f"IR:{code}" for code in rates)
                            + tuple(f"FX:{pair}" for pair in fx_pairs)
                            + tuple(f"EQ:{name}" for name in equities))
        if (not self.measure or not self.factor_order
                or self.factor_order != expected_factors
                or len(equities) > 1 or any(not name for name in equities)
                or len(rates) != len(set(rates)) or len(fx_pairs) != len(set(fx_pairs))
                or not self.path_ids or len(self.path_ids) != len(set(self.path_ids))
                or not self.stream_algorithm or isinstance(self.stream_seed, bool)
                or not isinstance(self.stream_seed, int) or self.stream_seed < 0):
            raise ValueError("invalid ordered cross-asset path identity")
        for field in ("rate_states", "fx_log_spots", "equity_log_spots"):
            normalized = []
            for key, source in getattr(self, field):
                values = np.array(source, dtype=float, copy=True)
                if values.shape != (n_dates, n_paths) or not np.isfinite(values).all():
                    raise ValueError(f"cross-asset {field} must be finite [date,path]")
                values.setflags(write=False)
                normalized.append((key, values))
            object.__setattr__(self, field, tuple(normalized))

    def rate(self, currency: str) -> np.ndarray:
        try:
            return dict(self.rate_states)[currency.upper()]
        except KeyError as exc:
            raise KeyError(f"no simulated LGM rate state for {currency}") from exc

    def fx_log_spot(self, pair: str) -> np.ndarray:
        try:
            return dict(self.fx_log_spots)[pair.upper()]
        except KeyError as exc:
            raise KeyError(f"no simulated FX log spot for {pair}") from exc


def _simulate_cross_asset_paths(
    spec: CrossAssetLgmSpec,
    grid: SimulationGrid,
    stream: SobolBridgeStream,
    path_count: int,
    *,
    initial_rate_states: Mapping[str, float],
    initial_fx_spots: Mapping[str, float],
    equity: EquityLgmFactor | None = None,
    path_start: int = 0,
    global_path_count: int | None = None,
    draws: np.ndarray | None = None,
    prepared: tuple[tuple[tuple[float, ...], np.ndarray, dict[str, float]], ...] | None = None,
) -> CrossAssetPaths:
    """Simulate ordered LGM states and FX log spots from explicit initial data.

    The default still evaluates the requested prefix at its existing matrix
    width. An explicit global path count opts into a slab of that full
    population; preserve the original global GEMM shape independently of
    the slab width, so BLAS kernel selection cannot quietly perturb the
    transition arithmetic. The extra workspace is one transition, not a
    full date-factor-path draw cube.
    """
    if global_path_count is None:
        if path_start != 0:
            raise ValueError("a non-prefix slab requires its global path count")
        global_path_count = path_count
    if (type(path_count) is not int or type(path_start) is not int
            or type(global_path_count) is not int or path_count <= 0
            or path_start < 0 or path_start + path_count > global_path_count
            or global_path_count > len(stream.path_ids)):
        raise ValueError("requested path slab is outside the global stream population")
    factor_order = spec.factor_order if equity is None else (*spec.factor_order, equity.factor_key)
    if (grid.model_clock != spec.process_clock
            or tuple(stream.model_times) != tuple(grid.model_times)
            or tuple(stream.factor_order) != factor_order
            or len(grid.model_times) < 2):
        raise ValueError("cross-asset model, grid, and random stream identity differ")
    raw_rates = tuple(initial_rate_states.items())
    raw_fx = tuple(initial_fx_spots.items())
    rate_initial = {code.upper(): float(value) for code, value in raw_rates}
    fx_initial = {pair.upper(): float(value) for pair, value in raw_fx}
    expected_rates = set(spec.currencies)
    expected_fx = {factor.pair for factor in spec.fx_factors}
    if (len(rate_initial) != len(raw_rates) or len(fx_initial) != len(raw_fx)
            or set(rate_initial) != expected_rates or set(fx_initial) != expected_fx
            or not all(isfinite(value) for value in rate_initial.values())
            or not all(isfinite(value) and value > 0 for value in fx_initial.values())):
        raise ValueError("explicit LGM initial states and oriented FX spots must cover the model")

    n_dates = len(grid.model_times)
    states = {currency: np.full((n_dates, path_count), rate_initial[currency], dtype=float)
              for currency in spec.currencies}
    fx_states = {pair: np.full((n_dates, path_count), log(fx_initial[pair]), dtype=float)
                 for pair in expected_fx}
    models = {currency: LGM1F(params) for currency, params in spec.rate_params}
    if equity is not None:
        equity.require_model(spec, grid.model_times[-1])
        eq_states = np.full((n_dates, path_count), log(equity.spot), dtype=float)
        eq_model = models[equity.currency]
    if draws is None:
        draws = stream.draws(path_start=path_start, path_count=path_count)
    padding = (None if path_count == global_path_count else
               np.zeros((len(factor_order), global_path_count), dtype=np.float64))
    slab = slice(path_start, path_start + path_count)
    for step, (start, end) in enumerate(zip(grid.model_times, grid.model_times[1:])):
        if prepared is None:
            moments = cross_asset_transition(spec, start, end, equity=equity)
            mean = moments.mean
            covariance = np.asarray(moments.covariance, dtype=float)
            factor = _ore_exact_covariance_factor(covariance)
        else:
            mean, factor, changes = prepared[step]
        step_draws = draws[step, :factor.shape[1], :]
        if padding is None:
            innovations = factor @ step_draws
        else:
            # The other columns are independent and their values discarded.
            # Keep the same contiguous leading dimension, global columns
            # and matrix shape as the existing full-population BLAS call.
            padding[:, slab] = step_draws
            innovations = (factor @ padding)[:, slab]
        for rate_index, currency in enumerate(spec.currencies):
            states[currency][step + 1] = (states[currency][step]
                + mean[rate_index] + innovations[rate_index])
        for fx_index, fx_factor in enumerate(spec.fx_factors):
            base, quote = fx_factor.base_currency, fx_factor.quote_currency
            if prepared is None:
                domestic_change = models[quote].H(end) - models[quote].H(start)
                foreign_change = models[base].H(end) - models[base].H(start)
            else:
                domestic_change, foreign_change = changes[quote], changes[base]
            row = len(spec.currencies) + fx_index
            fx_states[fx_factor.pair][step + 1] = (
                fx_states[fx_factor.pair][step] + mean[row]
                + domestic_change * states[quote][step]
                - foreign_change * states[base][step] + innovations[row])

        if equity is not None:
            eq_states[step + 1] = (eq_states[step] + mean[-1] + innovations[-1]
                                    + (eq_model.H(end) - eq_model.H(start)) * states[equity.currency][step])

    path_ids = tuple(stream.path_ids[slab])
    return CrossAssetPaths(grid, spec.measure, factor_order,
        tuple((currency, states[currency]) for currency in spec.currencies),
        tuple((factor.pair, fx_states[factor.pair]) for factor in spec.fx_factors),
        path_ids, stream.algorithm, stream.seed,
        equity_log_spots=((equity.name, eq_states),) if equity is not None else ())


def simulate_cross_asset_paths(
    spec: CrossAssetLgmSpec,
    grid: SimulationGrid,
    stream: SobolBridgeStream,
    path_count: int,
    *,
    initial_rate_states: Mapping[str, float],
    initial_fx_spots: Mapping[str, float],
    equity: EquityLgmFactor | None = None,
    path_start: int = 0,
    global_path_count: int | None = None,
) -> CrossAssetPaths:
    """Simulate the ordinary prefix or an explicit global-population slab."""
    return _simulate_cross_asset_paths(
        spec, grid, stream, path_count, initial_rate_states=initial_rate_states,
        initial_fx_spots=initial_fx_spots, equity=equity, path_start=path_start,
        global_path_count=global_path_count)


def iter_cross_asset_path_slabs(
    spec: CrossAssetLgmSpec,
    grid: SimulationGrid,
    stream: SobolBridgeStream,
    global_path_count: int,
    slab_size: int,
    *,
    initial_rate_states: Mapping[str, float],
    initial_fx_spots: Mapping[str, float],
    equity: EquityLgmFactor | None = None,
) -> Iterator[CrossAssetPaths]:
    """Opt-in bounded forward stream using the original global transition shape.

    Own one independent cursor and one prepared transition per source date.
    A consumer must process each yielded slab before advancing to bound its
    retained data. The shorter final slab keeps its global sample identities
    and uses the same per-step matrix shape as the full-population run.
    """
    if (not isinstance(stream, SobolBridgeStream)
            or type(global_path_count) is not int
            or not 0 < global_path_count <= len(stream.path_ids)
            or type(slab_size) is not int or slab_size <= 0):
        raise ValueError("invalid bounded path slab population or width")
    factors = spec.factor_order if equity is None else (*spec.factor_order, equity.factor_key)
    if (grid.model_clock != spec.process_clock
            or tuple(stream.model_times) != tuple(grid.model_times)
            or tuple(stream.factor_order) != factors
            or len(grid.model_times) < 2):
        raise ValueError("cross-asset model, grid, and random stream identity differ")
    # Snapshot initial mappings once, before yielding to a consumer that may
    # mutate caller-owned dicts. Do not accept a cursor or prepared factors
    # from another source or process identity.
    initial_rate_states = dict(initial_rate_states)
    initial_fx_spots = dict(initial_fx_spots)
    if equity is not None:
        equity.require_model(spec, grid.model_times[-1])
    transitions = []
    models = {code: LGM1F(params) for code, params in spec.rate_params} if spec.fx_factors else {}
    for start, end in zip(grid.model_times, grid.model_times[1:]):
        moments = cross_asset_transition(spec, start, end, equity=equity)
        factor = _ore_exact_covariance_factor(np.asarray(moments.covariance, dtype=float))
        changes = {code: model.H(end) - model.H(start) for code, model in models.items()}
        transitions.append((moments.mean, factor, changes))
    prepared = tuple(transitions)
    cursor = stream.cursor()
    for start in range(0, global_path_count, slab_size):
        count = min(slab_size, global_path_count - start)
        draws = cursor.draws(start, count)
        yield _simulate_cross_asset_paths(
            spec, grid, stream, count, initial_rate_states=initial_rate_states,
            initial_fx_spots=initial_fx_spots, equity=equity,
            path_start=start, global_path_count=global_path_count,
            draws=draws, prepared=prepared)
        # Do not retain the previous draw slab while constructing the next.
        del draws


__all__ = ["CrossAssetPaths", "simulate_cross_asset_paths", "iter_cross_asset_path_slabs"]
