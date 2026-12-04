"""Independent Gaussian LGM and deterministic-rate FX scenario kernels.

This module generates factor scenarios only. It does not calibrate models or
construct scenario discount/forward curves for valuation.

For the one-factor LGM, ``zeta(t) = integral_0^t alpha(s)^2/scaling^2 ds`` is
the exact variance clock and ``H(t) = shift + scaling * integral_0^t
exp(-integral_0^u kappa(s) ds) du`` is the bond loading. Conditional bonds are
anchored to the initial curve. Output arrays use ``[date, path]``; exposure
adapters explicitly transpose numeraires to ``[path, date]``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, sqrt
from types import MappingProxyType
from typing import Mapping, Protocol
from uuid import uuid4

import numpy as np
from ingot.curve_views import curve_fingerprint
from ingot.scenario_identity import ScenarioIdentity, canonical_day_counter


class DiscountCurve(Protocol):
    """Continuous-time curve with explicit provenance; never snaps time to dates."""
    reference_date: date
    day_counter: str
    interpolation: str
    horizon: float
    provenance: str
    def discount(self, time: float) -> float: ...
    def instantaneous_forward(self, time: float) -> float: ...


def _piecewise(times: tuple[float, ...], values: tuple[float, ...], t: float) -> float:
    i = int(np.searchsorted(times, t, side="right"))
    return values[i]


@dataclass(frozen=True, slots=True)
class LGMParams:
    """Piecewise-constant LGM ``alpha``/``kappa`` parameters in model years.

    Knot arrays mark changes after time zero; each value array has one more
    entry than its knot array. ``scaling`` rescales both the variance clock
    and loading as used by the implemented reference parametrization. Calibrated
    parameters must also carry a reference date and canonical day counter, which
    simulation checks against the grid. Values and provenance are fingerprinted
    into paths; manually specified schedules use explicit ``manual-`` provenance.
    """
    alpha_times: tuple[float, ...]
    alpha_values: tuple[float, ...]
    kappa_times: tuple[float, ...]
    kappa_values: tuple[float, ...]
    shift: float = 0.0
    scaling: float = 1.0
    model_reference_date: date | None = None
    model_day_counter: str | None = None
    provenance: str = "manual-explicit"

    def __post_init__(self):
        for name in ("alpha_times", "alpha_values", "kappa_times", "kappa_values"):
            object.__setattr__(self, name, tuple(float(x) for x in getattr(self, name)))
        for name, knots, values in (("alpha", self.alpha_times, self.alpha_values), ("kappa", self.kappa_times, self.kappa_values)):
            if len(values) != len(knots) + 1 or any(not isfinite(x) for x in (*knots, *values)):
                raise ValueError(f"{name} needs finite knots and one more value than knots")
            if any(x <= 0 for x in knots) or any(b <= a for a, b in zip(knots, knots[1:])):
                raise ValueError(f"{name} knots must be strictly increasing and positive")
        if any(x < 0 for x in self.alpha_values) or not isfinite(self.shift) or not isfinite(self.scaling) or self.scaling <= 0:
            raise ValueError("alpha must be non-negative; shift finite and scaling positive")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("LGM parameter provenance must be non-empty")
        if self.model_reference_date is not None:
            if isinstance(self.model_reference_date, datetime) or not isinstance(self.model_reference_date, date):
                raise ValueError("model_reference_date must be a calendar date")
        if self.model_day_counter is not None:
            object.__setattr__(self, "model_day_counter", canonical_day_counter(self.model_day_counter))
        if (self.model_reference_date is None) != (self.model_day_counter is None):
            raise ValueError("model_reference_date and model_day_counter must be bound together")
        if not self.provenance.startswith("manual-") and self.model_reference_date is None:
            raise ValueError("calibrated LGM parameters require a reference date and day counter")

    @classmethod
    def constant(cls, alpha: float, kappa: float, shift: float = 0, scaling: float = 1, *,
                 model_reference_date: date | None = None,
                 model_day_counter: str | None = None,
                 provenance: str = "manual-explicit"):
        return cls((), (float(alpha),), (), (float(kappa),), float(shift), float(scaling),
                   model_reference_date, model_day_counter, provenance)


class LGM1F:
    """One-factor LGM identities with an exact piecewise variance clock.

    The simulated state is an integrated Gaussian factor with independent
    increments of variance ``zeta(t1)-zeta(t0)``; it is not an OU state whose
    transition mean is damped by ``kappa``. Mean reversion enters the loading
    ``H`` used by conditional bonds.
    """
    def __init__(self, params: LGMParams):
        self.params = params

    def zeta(self, t: float) -> float:
        """Compute exact ``integral alpha(u)^2/scaling^2 du`` through ``t``."""
        if t < 0 or not isfinite(t): raise ValueError("model time must be finite and non-negative")
        knots, vals = self.params.alpha_times, self.params.alpha_values
        edges = sorted({0.0, t, *(k for k in knots if 0 < k < t)})
        total = 0.0
        for a, b in zip(edges, edges[1:]):
            if b <= a: continue
            total += self.params.alpha_values[int(np.searchsorted(knots, a, side="right"))]**2 * (b-a)
        return total / self.params.scaling**2

    def H(self, t: float) -> float:
        """Compute the integrated mean-reversion loading ``H(t)``."""
        if t < 0 or not isfinite(t): raise ValueError("model time must be finite and non-negative")
        knots, vals = self.params.kappa_times, self.params.kappa_values
        edges = sorted({0.0, t, *(k for k in knots if 0 < k < t)})
        # H = shift + integral_0^t exp(-integral_0^u kappa(s) ds) du.
        integral_k = 0.0
        result = 0.0
        for a, b in zip(edges, edges[1:]):
            k = vals[int(np.searchsorted(knots, a, side="right"))]
            base = exp(-integral_k)
            result += base * (b-a if abs(k) < 1e-12 else -np.expm1(-k*(b-a))/k)
            integral_k += k*(b-a)
        return self.params.shift + self.params.scaling * result

    def conditional_bond(self, t: float, maturity: float, x_t, curve: DiscountCurve):
        """Return ``P(t,T)`` pathwise from the initial discount curve.

        The implemented identity is ``P(0,T)/P(0,t) * exp(-(H(T)-H(t))*x
        - 0.5*(H(T)^2-H(t)^2)*zeta(t))``. ``x_t`` may be scalar or a path
        vector; the returned shape follows NumPy broadcasting.
        """
        if maturity < t: raise ValueError("bond maturity must be at or after valuation time")
        if maturity == t: return np.ones_like(np.asarray(x_t, dtype=float))
        p0t, p0T = curve.discount(t), curve.discount(maturity)
        if p0t <= 0 or p0T <= 0: raise ValueError("discount curve must be positive")
        ht, hT, zt = self.H(t), self.H(maturity), self.zeta(t)
        return (p0T/p0t) * np.exp(-(hT-ht)*np.asarray(x_t) - 0.5*(hT*hT-ht*ht)*zt)

    def numeraire(self, t: float, x_t, curve: DiscountCurve):
        """Return the LGM numeraire ``exp(H*x + H^2*zeta/2) / P(0,t)``."""
        p = curve.discount(t)
        if p <= 0: raise ValueError("discount curve must be positive")
        h = self.H(t)
        return np.exp(h*np.asarray(x_t) + 0.5*h*h*self.zeta(t))/p


@dataclass(frozen=True, slots=True)
class SimulationGrid:
    """Paired calendar dates and model times with an explicit named clock.

    The coordinates are separate inputs: date ordering does not derive year
    fractions implicitly. The first point is model time zero and identifies
    the scenario identity's clock reference date.
    """
    calendar_dates: tuple[date, ...]
    model_times: tuple[float, ...]
    model_clock: str = "ACT/365F"

    def __post_init__(self):
        object.__setattr__(self, "calendar_dates", tuple(self.calendar_dates))
        object.__setattr__(self, "model_times", tuple(float(t) for t in self.model_times))
        if not self.model_clock or not self.model_clock.strip(): raise ValueError("model_clock must be named explicitly")
        object.__setattr__(self, "model_clock", canonical_day_counter(self.model_clock))
        if not self.calendar_dates or len(self.calendar_dates) != len(self.model_times): raise ValueError("calendar_dates and model_times must be non-empty and equal length")
        if any(isinstance(d, datetime) or not isinstance(d, date) for d in self.calendar_dates): raise ValueError("grid calendar entries must be dates")
        if any(b <= a for a,b in zip(self.calendar_dates, self.calendar_dates[1:])): raise ValueError("calendar dates must strictly increase")
        if any(not isfinite(t) or t < 0 for t in self.model_times) or any(b <= a for a,b in zip(self.model_times, self.model_times[1:])): raise ValueError("model times must be finite, non-negative and strictly increasing")
        if self.model_times[0] != 0: raise ValueError("first model time must be zero")


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    """Reproducibility labels and measure restrictions for one simulation.

    A fixed seed/RNG reproduces draws; supply ``run_id`` when results must
    join through a stable identity across separately constructed objects.
    Empty IDs are generated uniquely.
    """
    paths: int
    seed: int
    base_currency: str
    measure_currency: str
    measure: str
    rng: str = "PCG64"
    antithetic: bool = False
    run_id: str = ""

    def __post_init__(self):
        if not isinstance(self.paths, int) or self.paths <= 0: raise ValueError("paths must be a positive integer")
        if not isinstance(self.seed, int) or self.seed < 0: raise ValueError("seed must be a non-negative integer")
        if not self.run_id:
            object.__setattr__(self, "run_id", uuid4().hex)
        if len(self.base_currency) != 3 or len(self.measure_currency) != 3: raise ValueError("base_currency and measure_currency must be three-letter codes")
        if self.measure not in {"LGM", "QUOTE_CURRENCY"}: raise ValueError("supported measures are LGM and QUOTE_CURRENCY")
        if self.rng.upper() not in {"PCG64", "MT19937"}: raise ValueError("supported RNGs are PCG64 and MT19937")

    def generator(self):
        """Create a fresh NumPy generator for the selected seeded bit generator."""
        bitgen = np.random.PCG64(self.seed) if self.rng.upper() == "PCG64" else np.random.MT19937(self.seed)
        return np.random.Generator(bitgen)


@dataclass(frozen=True, slots=True)
class MultiCcyLgmParams:
    ir_params: Mapping[str, LGMParams]
    fx_vols: Mapping[str, tuple[tuple[float, ...], tuple[float, ...]]]
    correlation: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        ir = {k.upper(): v for k,v in self.ir_params.items()}
        fx = {k.upper().replace("-", "/"): (tuple(float(t) for t in v[0]), tuple(float(x) for x in v[1])) for k,v in self.fx_vols.items()}
        if not ir: raise ValueError("at least one IR currency is required")
        for pair,(knots, vols) in fx.items():
            parts=pair.split("/")
            if len(parts)!=2 or any(len(x)!=3 for x in parts) or len(vols)!=len(knots)+1 or any(x<0 or not isfinite(x) for x in (*knots,*vols)) or any(b<=a for a,b in zip(knots,knots[1:])): raise ValueError(f"invalid FX volatility specification {pair}")
        labels=tuple([f"IR:{c}" for c in sorted(ir)]+[f"FX:{p}" for p in sorted(fx)])
        corr=np.asarray(self.correlation,dtype=float)
        if corr.shape!=(len(labels),len(labels)) or not np.isfinite(corr).all() or not np.allclose(corr,corr.T,atol=1e-12,rtol=0) or not np.allclose(np.diag(corr),1,atol=1e-12,rtol=0): raise ValueError("correlation must be finite, symmetric and unit diagonal")
        if np.linalg.eigvalsh(corr)[0] < -1e-12: raise ValueError("correlation must be positive semidefinite")
        for knots, _ in fx.values():
            if any(t <= 0 for t in knots): raise ValueError("FX volatility knots must be positive")
        object.__setattr__(self,"ir_params",MappingProxyType(ir)); object.__setattr__(self,"fx_vols",MappingProxyType(fx)); object.__setattr__(self,"correlation",tuple(map(tuple,corr)))


@dataclass(frozen=True, slots=True)
class ScenarioPaths:
    """Factor outputs; each state and numeraire is in ``[date, path]`` order.

    This object is not a set of scenario discount or forwarding curves. The
    carried identity binds arrays to currencies, measure, clock and path order.
    """
    rate_states: Mapping[str, np.ndarray]
    fx_spots: Mapping[str, np.ndarray]
    numeraires: Mapping[str, np.ndarray]
    grid: SimulationGrid
    path_ids: tuple[int, ...]
    base_currency: str
    measure_currency: str
    measure: str
    identity: ScenarioIdentity
    model_fingerprints: Mapping[str, str]
    model_spec_fingerprint: str
    curve_fingerprints: Mapping[str, str]
    grid_fingerprint: str

    def __post_init__(self):
        paths = tuple(self.path_ids)
        if paths != self.identity.path_ids or not paths:
            raise ValueError("scenario path IDs must exactly match scenario identity")
        if (self.identity.base_currency != self.base_currency.upper()
                or self.identity.measure_currency != self.measure_currency.upper()
                or self.identity.measure != self.measure
                or self.identity.clock_reference_date != self.grid.calendar_dates[0]
                or self.identity.day_counter != self.grid.model_clock):
            raise ValueError("scenario identity metadata must match paths and grid")
        expected_grid = _grid_fingerprint(self.grid)
        if self.grid_fingerprint != expected_grid:
            raise ValueError("scenario grid differs from the grid used to generate these paths")
        ndate, npath = len(self.grid.calendar_dates), len(paths)
        rates = {str(k).upper(): _validated_path_array(v, (ndate, npath), f"rate_states[{k}]")
                 for k, v in self.rate_states.items()}
        fx = {str(k).upper(): _validated_path_array(v, (ndate, npath), f"fx_spots[{k}]", positive=True)
              for k, v in self.fx_spots.items()}
        nums = {str(k).upper(): _validated_path_array(v, (ndate, npath), f"numeraires[{k}]", positive=True)
                for k, v in self.numeraires.items()}
        if set(rates) != set(self.model_fingerprints) or set(rates) != set(nums):
            raise ValueError("scenario model fingerprints, rates, and numeraires must cover the same currencies")
        if not rates or any(not isinstance(v, str) or not v for v in self.model_fingerprints.values()):
            raise ValueError("scenario model parameter fingerprints must be non-empty")
        if not isinstance(self.model_spec_fingerprint, str) or not self.model_spec_fingerprint:
            raise ValueError("scenario model specification fingerprint must be non-empty")
        if not self.curve_fingerprints or any(not isinstance(v, str) or not v for v in self.curve_fingerprints.values()):
            raise ValueError("scenario curve fingerprints must be non-empty")
        if not set(rates).issubset(self.curve_fingerprints):
            raise ValueError("scenario curves must cover each simulated rate currency")
        for currency, values in nums.items():
            if not np.allclose(values[0], 1.0, rtol=0.0, atol=1e-12):
                raise ValueError(f"{currency} numeraire must be normalized to N(0)=1")
        object.__setattr__(self, "rate_states", MappingProxyType(rates))
        object.__setattr__(self, "fx_spots", MappingProxyType(fx))
        object.__setattr__(self, "numeraires", MappingProxyType(nums))
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "base_currency", self.base_currency.upper())
        object.__setattr__(self, "measure_currency", self.measure_currency.upper())
        object.__setattr__(self, "model_fingerprints", MappingProxyType(dict(self.model_fingerprints)))
        object.__setattr__(self, "curve_fingerprints", MappingProxyType(dict(self.curve_fingerprints)))


def _validated_path_array(value, shape, name, *, positive=False):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite [date, path] array with shape {shape}")
    if positive and np.any(result <= 0):
        raise ValueError(f"{name} must contain positive values")
    result.setflags(write=False)
    return result


def _grid_fingerprint(grid: SimulationGrid) -> str:
    payload = repr((grid.model_clock, tuple(grid.calendar_dates), tuple(grid.model_times)))
    return sha256(payload.encode("utf-8")).hexdigest()


def parameter_fingerprint(params: LGMParams) -> str:
    """Stable fingerprint for the frozen LGM parameter schedule."""
    if not isinstance(params, LGMParams):
        raise ValueError("expected immutable LGMParams")
    return sha256(repr(params).encode("utf-8")).hexdigest()


def model_spec_fingerprint(params: MultiCcyLgmParams) -> str:
    """Fingerprint the complete IR/FX volatility and correlation specification."""
    if not isinstance(params, MultiCcyLgmParams):
        raise ValueError("expected immutable MultiCcyLgmParams")
    return sha256(repr(params).encode("utf-8")).hexdigest()


def build_process_time_grid(mandatory_times, steps_per_year: int = 0) -> np.ndarray:
    """Refine model times using the mandatory-boundary convention of ORE TimeGrid."""
    steps_per_year = int(steps_per_year)
    mandatory = np.asarray(tuple(float(x) for x in mandatory_times), dtype=float)
    if steps_per_year < 0: raise ValueError("steps_per_year must be non-negative")
    if mandatory.ndim != 1 or mandatory.size == 0 or not np.isfinite(mandatory).all() or np.any(mandatory < 0) or np.any(np.diff(mandatory) <= 0):
        raise ValueError("mandatory_times must be finite, non-negative, non-empty and strictly increasing")
    if mandatory[0] > 0: mandatory = np.concatenate(([0.], mandatory))
    if mandatory.size == 1: return mandatory
    n = max(int(np.floor(steps_per_year*mandatory[-1]+1)), 1)
    dt_max = mandatory[-1]/n
    result, period_begin = [0.], 0.
    for end in mandatory:
        end = float(end)
        if end <= 0: continue
        count = max(int(np.floor((end-period_begin)/dt_max+.5)), 1)
        dt = (end-period_begin)/count
        result.extend(period_begin+j*dt for j in range(1,count+1))
        period_begin=end
    return np.asarray(result)


def _integrated_covariance(a: LGMParams, b: LGMParams, t0: float, t1: float, rho: float) -> float:
    """Exact rho integral(alpha_a alpha_b) over the union of volatility knots."""
    edges = sorted({t0, t1, *(t for t in a.alpha_times if t0 < t < t1), *(t for t in b.alpha_times if t0 < t < t1)})
    total = 0.0
    for left, right in zip(edges, edges[1:]):
        aa = _piecewise(a.alpha_times, a.alpha_values, left) / a.scaling
        ab = _piecewise(b.alpha_times, b.alpha_values, left) / b.scaling
        total += rho * aa * ab * (right-left)
    return total


def simulate(params: MultiCcyLgmParams, curves: Mapping[str, DiscountCurve], spots: Mapping[str, float], grid: SimulationGrid, config: SimulationConfig, initial_rate_states: Mapping[str, float] | None = None) -> ScenarioPaths:
    """Simulate one LGM currency, or one FX pair with deterministic rate curves.

    For a single currency the LGM state uses exact integrated-variance
    increments. For one FX pair the rate curves are deterministic and quote
    per base spot has quote-measure drift ``f_quote - f_base`` in log space.
    Stochastic cross-currency IR/FX dynamics are rejected until a
    domestic-measure transition has been independently verified.
    """
    ir = tuple(sorted(params.ir_params))
    fx = tuple(sorted(params.fx_vols))
    if not ir or len(ir) > 2:
        raise ValueError("supported dynamics require one LGM currency or two deterministic FX rate curves")
    if len(ir) > 1 and not fx:
        raise ValueError("stochastic multi-currency LGM is unsupported")
    if fx and len(fx) != 1:
        raise ValueError("only one FX pair is supported")
    if fx and any(any(alpha != 0 for alpha in params.ir_params[c].alpha_values) for c in ir):
        raise ValueError("stochastic multi-currency IR/FX dynamics are unsupported; FX requires deterministic rate factors")
    if set(curves) < set(ir):
        raise ValueError("explicit discount and instantaneous-forward curves are required for every rate currency")
    for currency in ir:
        model_params = params.ir_params[currency]
        if (model_params.model_reference_date is not None
                and model_params.model_reference_date != grid.calendar_dates[0]):
            raise ValueError(f"LGM model reference date for {currency} must match the scenario grid")
        if (model_params.model_day_counter is not None
                and model_params.model_day_counter != grid.model_clock):
            raise ValueError(f"LGM model day counter for {currency} must match the scenario grid clock")
        if not model_params.provenance.strip():
            raise ValueError(f"LGM parameter provenance for {currency} must be non-empty")
    if fx:
        base, quote = fx[0].split("/")
        if set(ir) != {base, quote} or not {base, quote}.issubset(curves):
            raise ValueError("FX requires deterministic rate models and curves for both pair currencies")
        if config.base_currency.upper() != quote or config.measure_currency.upper() != quote or config.measure != "QUOTE_CURRENCY":
            raise ValueError("FX spot is quote per base; base_currency and quote-currency measure must equal the quote currency")
    elif len(ir) != 1 or config.base_currency.upper() != ir[0] or config.measure_currency.upper() != ir[0] or config.measure != "LGM":
        raise ValueError("single-currency LGM requires the LGM measure and base/measure currency equal to its currency")

    spotmap = {k.upper().replace("-", "/"): float(v) for k, v in spots.items()}
    if any(p not in spotmap or not isfinite(spotmap[p]) or spotmap[p] <= 0 for p in fx):
        raise ValueError("positive initial spot required for every configured FX pair")
    if any(not isfinite(float(v)) for v in (initial_rate_states or {}).values()):
        raise ValueError("initial rate states must be finite")
    if any(float(v) != 0.0 for v in (initial_rate_states or {}).values()):
        raise ValueError("fresh simulations require zero initial LGM states")
    for ccy in ir:
        if not np.isclose(curves[ccy].discount(0.0), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError(f"initial discount curve for {ccy} must satisfy P0(0)=1")
    normalized_curves = {str(k).upper(): v for k, v in curves.items()}
    if len(normalized_curves) != len(curves):
        raise ValueError("curve currency keys must be unique ignoring case")
    curve_fingerprints = {}
    for currency, curve in normalized_curves.items():
        if canonical_day_counter(curve.day_counter) != grid.model_clock:
            raise ValueError(f"curve day counter for {currency} must match the scenario grid clock")
        curve_fingerprints[currency] = curve_fingerprint(curve, grid.calendar_dates, grid.model_times)

    # Split at every volatility breakpoint so no bucket is sampled by midpoint
    # across a parameter discontinuity. Output remains [date, path].
    output_times = grid.model_times
    # Single-factor LGM uses its exact integrated variance over each requested
    # interval, preserving reference draw order. Only FX volatility jumps need
    # additional stochastic transition boundaries.
    knots = {t for p in fx for t in params.fx_vols[p][0]}
    internal = tuple(sorted({*output_times, *(t for t in knots if 0 < t < output_times[-1])}))
    output_index = {t: i for i, t in enumerate(internal)}
    rng = config.generator()
    paths = config.paths
    models = {c: LGM1F(params.ir_params[c]) for c in ir}
    state = {c: np.full(paths, float((initial_rate_states or {}).get(c, 0.0))) for c in ir}
    log_spot = {p: np.full(paths, np.log(spotmap[p])) for p in fx}
    rate_out = {c: np.zeros((len(output_times), paths)) for c in ir}
    fx_out = {p: np.zeros((len(output_times), paths)) for p in fx}
    for c in ir: rate_out[c][0] = state[c]
    for p in fx: fx_out[p][0] = spotmap[p]
    half = (paths + 1) // 2 if config.antithetic else paths

    for i, (t0, t1) in enumerate(zip(internal, internal[1:])):
        width = t1-t0
        draws = rng.standard_normal((len(ir) + len(fx), half))
        if config.antithetic: draws = np.concatenate((draws, -draws), axis=1)[:, :paths]
        for j, c in enumerate(ir):
            variance = models[c].zeta(t1)-models[c].zeta(t0)
            state[c] = state[c] + sqrt(max(variance, 0.0))*draws[j]
        for j, p in enumerate(fx, start=len(ir)):
            base_ccy, quote_ccy = p.split("/")
            knots_fx, vols = params.fx_vols[p]
            sigma = _piecewise(knots_fx, vols, t0)
            mid = (t0+t1)/2
            carry = curves[quote_ccy].instantaneous_forward(mid)-curves[base_ccy].instantaneous_forward(mid)
            log_spot[p] = log_spot[p] + (carry-.5*sigma*sigma)*width + sigma*sqrt(width)*draws[j]
        if t1 in output_index:
            row = output_index[t1]
            if t1 in output_times:
                for c in ir: rate_out[c][grid.model_times.index(t1)] = state[c]
                for p in fx: fx_out[p][grid.model_times.index(t1)] = np.exp(log_spot[p])

    nums = {c: np.vstack([models[c].numeraire(t, rate_out[c][i], curves[c]) for i, t in enumerate(output_times)]) for c in ir}
    # Normalize pathwise at the initial state, so every reported N(0) is one.
    for c in ir: nums[c] /= nums[c][0].copy()
    for arr in (*rate_out.values(), *fx_out.values(), *nums.values()): arr.setflags(write=False)
    path_ids = tuple(range(paths))
    identity = ScenarioIdentity(config.run_id, config.base_currency, config.measure_currency,
                                config.measure, grid.calendar_dates[0], grid.model_clock, path_ids)
    return ScenarioPaths(MappingProxyType(rate_out), MappingProxyType(fx_out), MappingProxyType(nums), grid,
                         path_ids, config.base_currency.upper(), config.measure_currency.upper(), config.measure, identity,
                         MappingProxyType({c: parameter_fingerprint(params.ir_params[c]) for c in ir}),
                         model_spec_fingerprint(params),
                         MappingProxyType(curve_fingerprints), _grid_fingerprint(grid))


__all__=["DiscountCurve","LGMParams","LGM1F","MultiCcyLgmParams","SimulationGrid","SimulationConfig","ScenarioPaths","ScenarioIdentity","build_process_time_grid","parameter_fingerprint","model_spec_fingerprint","simulate"]
