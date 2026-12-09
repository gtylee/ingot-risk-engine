"""Research-only anchored AAD loss surrogates; statistical, never hard bounds."""
from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from fractions import Fraction
from hashlib import sha256
from math import ceil

import numpy as np

from ingot.exposure.array_storage import Float64Array
from ingot.market_risk._surrogate_book import ResolvedSurrogateBook
from ingot.market_risk.empirical_tail import validate_confidence
from ingot.market_risk.exact_reference import TailRisk, weighted_var_es
from ingot.market_risk.rank_refinement import TailRefinementResult, refine_tail_risk
from ingot.market_risk.shocks import MarketShockBatch
from ingot.numerical.tensor_contracts import GradientResult


_MAX_FIT_ROWS = 4096
_MAX_FACTORS = 512
_MAX_RANK = 16
_PREDICTION_SLAB = 2048
_FIT_TOKEN = object()


def _row_keys(rows):
    # Signed zero is the same physical market level for leakage detection.
    canonical = np.ascontiguousarray(rows, dtype="<f8")
    negative_zeros = (canonical == 0.) & np.signbit(canonical)
    if np.any(negative_zeros):
        canonical = canonical.copy()
        canonical[negative_zeros] = 0.
    return frozenset(sha256(row.tobytes()).hexdigest() for row in canonical)


def _require_equal_mass(batch):
    # This split residual diagnostic is an unweighted, exchangeability-based
    # procedure; it is not a weighted conformal calibration.
    w = batch.weights
    if np.any(w <= 0) or np.any(w != w[0]):
        raise ValueError("surrogate research requires equally weighted positive-mass rows")


def _quadratic_features(projected):
    r = projected.shape[1]
    return np.column_stack(tuple(projected[:, i] * projected[:, j]
                                 for i in range(r) for j in range(i, r)))


def _prediction(shifts, gradient, scale, directions, coefficients):
    # Exact local derivative of NPV implies negative gradient for losses.
    result = -(shifts @ gradient)
    if len(coefficients):
        normalized = shifts / scale
        result += _quadratic_features(normalized @ directions.T) @ coefficients
    if not np.isfinite(result).all():
        raise ValueError("nonfinite surrogate prediction; use exact repricing")
    return result


def _calibration_radius(errors, coverage):
    # Split calibration of absolute errors: exact finite sample rank (no
    # interpolated quantile). Under exchangeability this is a marginal
    # prediction diagnostic, never simultaneous rank or VaR/ES assurance.
    quantile = ceil((len(errors) + 1) * Fraction(str(coverage)))
    if quantile > len(errors):
        raise ValueError("insufficient calibration scenarios for requested residual coverage")
    return float(np.partition(errors, quantile - 1)[quantile - 1])


@dataclass(frozen=True, slots=True)
class SurrogatePrediction:
    fit_identity: str
    batch_digest: str
    scenario_ids: tuple[str, ...]
    losses: Float64Array
    residual_radius: float
    out_of_support_ids: tuple[str, ...]
    _token: InitVar[object] = None

    def __post_init__(self, _token):
        if _token is not _FIT_TOKEN:
            raise TypeError("use a fitted research surrogate to produce held-out predictions")

    @property
    def lower(self) -> np.ndarray:
        """Indicative lower residual envelope (NOT a guaranteed loss bound)."""
        return self.losses.array - self.residual_radius

    @property
    def upper(self) -> np.ndarray:
        """Indicative upper residual envelope (NOT a guaranteed loss bound)."""
        return self.losses.array + self.residual_radius


@dataclass(frozen=True, slots=True)
class GradientLossSurrogate:
    """Exact anchor + AAD delta + optional fitted quadratic residual.

    PCA directions and coefficients are fitted on training shifts/values only.
    The optional quadratic restores curvature heuristically, not AAD Hessians
    or certified error bounds. Its value and gradient at zero shift are zero.
    Calibration uses a separate exact-priced fold. No model selection or
    threshold tuning uses a future held-back batch.
    """

    book: ResolvedSurrogateBook
    gradient: GradientResult
    base_id: str
    train_digest: str
    calibration_digest: str
    train_ids: tuple[str, ...]
    calibration_ids: tuple[str, ...]
    coverage: float
    residual_radius: float
    rank: int
    _scale: Float64Array = field(repr=False)
    _directions: Float64Array | None = field(repr=False)
    _coefficients: tuple[float, ...]
    _train_abs: Float64Array = field(repr=False)
    _train_radius: float
    _known_rows: frozenset[str] = field(repr=False)
    identity: str = field(init=False)
    # Guard ordinary direct construction / dataclass replacement. The model
    # is an authenticated research fit, not an arbitrary coefficient label.
    _token: InitVar[object] = None

    def __post_init__(self, _token):
        if _token is not _FIT_TOKEN:
            raise TypeError("use fit_gradient_loss_surrogate on independent source folds")
        identity = sha256(repr((
            self.book.identity, self.gradient, self.base_id,
            self.train_digest, self.calibration_digest,
            self.coverage, self.residual_radius, self.rank,
            self._scale.array.tolist(),
            None if self._directions is None else self._directions.array.tolist(),
            self._coefficients, self._train_abs.array.tolist(), self._train_radius,
        )).encode()).hexdigest()
        object.__setattr__(self, "identity", identity)

    def _parameters(self):
        return (np.asarray(self.gradient.values), self._scale.array,
                np.empty((0, len(self.gradient.values))) if self._directions is None
                else self._directions.array, np.asarray(self._coefficients))

    def predict(self, holdout: MarketShockBatch) -> SurrogatePrediction:
        """Immutable held-out loss proxies, with mandatory exact stress IDs."""
        self.book.validate_batch(holdout)
        _require_equal_mass(holdout)
        if holdout.base_id != self.base_id:
            raise ValueError("held-out batch must use the fitted explicit base ID")
        if set(holdout.scenario_ids) & (set(self.train_ids) | set(self.calibration_ids)):
            raise ValueError("holdout scenario identities overlap fit/calibration folds")
        n = len(holdout.scenario_ids)
        base = np.asarray(self.book.base_values)
        gradient, scale, directions, coefficients = self._parameters()
        losses = np.empty(n, dtype=np.float64)
        outside: list[str] = []
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                for lo in range(0, n, _PREDICTION_SLAB):
                    hi = min(n, lo + _PREDICTION_SLAB)
                    rows = holdout.scenario_value_matrix(range(lo, hi))
                    self.book._validate_levels(rows)
                    if _row_keys(rows) & self._known_rows:
                        raise ValueError("holdout physical market levels overlap fit/calibration folds")
                    shifts = rows - base
                    normalized = shifts / scale
                    out = (np.any(np.abs(normalized) > self._train_abs.array, axis=1)
                           | (np.linalg.norm(normalized, axis=1) > self._train_radius))
                    outside.extend(holdout.scenario_ids[lo+i] for i in np.flatnonzero(out))
                    losses[lo:hi] = _prediction(shifts, gradient, scale, directions, coefficients)
                if not np.isfinite(losses + self.residual_radius).all() or not np.isfinite(
                        losses - self.residual_radius).all():
                    raise ValueError("nonfinite residual envelope; use exact repricing")
        except FloatingPointError as exc:
            raise ValueError("nonfinite surrogate arithmetic; use exact repricing") from exc
        return SurrogatePrediction(
            self.identity, holdout.digest, holdout.scenario_ids,
            Float64Array.from_values(losses, (n,), name="estimated losses"),
            self.residual_radius, tuple(outside), _token=_FIT_TOKEN)


def fit_gradient_loss_surrogate(
    book: ResolvedSurrogateBook,
    training: MarketShockBatch,
    calibration: MarketShockBatch,
    *,
    rank: int = 0,
    residual_coverage: float = .99,
    device: str = "cpu",
) -> GradientLossSurrogate:
    """Fit a delta-only (rank 0) or low-rank quadratic correction.

    Actual existing float64 NumPy pricing supplies quadratic training and
    all calibration losses; actual Torch AAD supplies the anchor gradient. Training PCA and
    regression never receive calibration labels. The separate residual
    quantile is only a marginal statistical diagnostic if samples are
    exchangeable; the caller owns this assumption and source split design.
    """
    if not isinstance(book, ResolvedSurrogateBook):
        raise TypeError("typed resolved NPV source book required")
    book.validate_batch(training)
    book.validate_batch(calibration)
    _require_equal_mass(training)
    _require_equal_mass(calibration)
    if training.base_id != calibration.base_id:
        raise ValueError("training/calibration must use the same explicit base")
    if set(training.scenario_ids) & set(calibration.scenario_ids):
        raise ValueError("training and calibration scenario identities overlap")
    d = len(book.risk_axis.keys)
    n, m = len(training.scenario_ids), len(calibration.scenario_ids)
    if not 2 <= n <= _MAX_FIT_ROWS or not 2 <= m <= _MAX_FIT_ROWS or d > _MAX_FACTORS:
        raise ValueError("research fit exceeds supported row or physical-factor limits")
    if type(rank) is not int or not 0 <= rank <= min(d, _MAX_RANK):
        raise ValueError("quadratic correction rank outside explicit research limits")
    columns = rank*(rank+1)//2
    if rank and n < 2 * columns:
        raise ValueError("insufficient training rows for selected quadratic rank")
    coverage = validate_confidence(residual_coverage)
    if ceil((m + 1) * Fraction(str(coverage))) > m:
        raise ValueError("insufficient calibration scenarios for requested residual coverage")

    train, cal = training.scenario_value_matrix(), calibration.scenario_value_matrix()
    book._validate_levels(train)
    book._validate_levels(cal)
    train_keys, cal_keys = _row_keys(train), _row_keys(cal)
    if train_keys & cal_keys:
        raise ValueError("training/calibration physical market levels overlap")
    gradient = book.differentiate(device=device)
    g = np.asarray(gradient.values)
    base = np.asarray(book.base_values)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            shifts = train - base
            rms = np.sqrt(np.mean(shifts*shifts, axis=0))
            scale = np.where(rms > 0., rms, 1.)
            normalized = shifts / scale
            max_abs = np.max(np.abs(normalized), axis=0)
            radius = float(np.max(np.linalg.norm(normalized, axis=1)))
            directions = np.empty((0, d), dtype=np.float64)
            coefficients = np.empty(0, dtype=np.float64)
            if rank:
                _, eigenvalues, eigenvectors = np.linalg.svd(normalized, full_matrices=False)
                if len(eigenvalues) < rank or eigenvalues[rank-1] <= eigenvalues[0]*1e-12:
                    raise ValueError("insufficient independent training shock directions")
                directions = eigenvectors[:rank]
                targets = book.exact_losses(training, training.scenario_ids)
                residual = targets - (-(shifts @ g))
                design = _quadratic_features(normalized @ directions.T)
                coefficients, _, fitted_rank, singular = np.linalg.lstsq(design, residual, rcond=None)
                if fitted_rank != columns or singular[-1] <= singular[0]*1e-12:
                    raise ValueError("quadratic correction design is rank deficient or ill conditioned")
            targets = book.exact_losses(calibration, calibration.scenario_ids)
            predicted = _prediction(cal - base, g, scale, directions, coefficients)
            error = np.abs(targets - predicted)
            calibration_radius = _calibration_radius(error, coverage)
            if not np.isfinite(calibration_radius):
                raise ValueError("nonfinite calibration radius")
    except FloatingPointError as exc:
        raise ValueError("nonfinite fit arithmetic; use exact repricing") from exc
    return GradientLossSurrogate(
        book=book, gradient=gradient, base_id=training.base_id,
        train_digest=training.digest, calibration_digest=calibration.digest,
        train_ids=training.scenario_ids, calibration_ids=calibration.scenario_ids,
        coverage=coverage, residual_radius=calibration_radius, rank=rank,
        _scale=Float64Array.from_values(scale, (d,), name="training scales"),
        _directions=None if not rank else Float64Array.from_values(
            directions, (rank, d), name="training shock directions"),
        _coefficients=tuple(map(float, coefficients)),
        _train_abs=Float64Array.from_values(max_abs, (d,), name="training support"),
        _train_radius=radius, _known_rows=train_keys | cal_keys, _token=_FIT_TOKEN,
    )


@dataclass(frozen=True, slots=True)
class SurrogateRiskEstimate:
    prediction: SurrogatePrediction
    risk: TailRisk
    refinement: TailRefinementResult
    _token: InitVar[object] = None

    def __post_init__(self, _token):
        if _token is not _FIT_TOKEN:
            raise TypeError("use refine_surrogate_tail to produce a held-out risk estimate")

    @property
    def exact_count(self):
        # Includes prepriced mandatory out-of-support rows and all new
        # adaptive full-reference/near-tail rows.
        return len(self.refinement.exact_losses)

    @property
    def is_certified(self):
        return self.refinement.full_exact_reference


def refine_surrogate_tail(
    fit: GradientLossSurrogate,
    holdout: MarketShockBatch,
    *,
    confidence: float = .99,
    max_reprices: int | None = None,
    batch_size: int = 128,
) -> SurrogateRiskEstimate:
    """Refine a statistical proxy; exact fallback is default, budget explicit.

    Out-of-training-support scenarios MUST be priced exactly within the
    requested budget. Remaining budget goes to the common rank refiner
    under statistical assurance. An uncertified estimate uses the refined
    point losses, never represents its indicative interval as a hard bound.
    """
    if not isinstance(fit, GradientLossSurrogate):
        raise TypeError("typed independently fitted research surrogate required")
    level = validate_confidence(confidence)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch size must be a positive integer")
    pred = fit.predict(holdout)
    n = len(pred.scenario_ids)
    budget = n if max_reprices is None else max_reprices
    if type(budget) is not int or not 0 <= budget <= n:
        raise ValueError("exact repricing budget outside held-out size")
    ids = pred.out_of_support_ids
    if len(ids) > budget:
        raise ValueError("exact budget cannot cover mandatory out-of-support scenarios")
    known = (dict(zip(ids, fit.book.exact_losses(holdout, ids), strict=True)) if ids else {})
    refinement = refine_tail_risk(
        pred.scenario_ids, pred.lower, pred.upper,
        lambda selected: fit.book.exact_losses(holdout, selected),
        confidence=level, weights=holdout.weights, assurance="statistical",
        max_reprices=budget-len(ids), batch_size=batch_size, exact_losses=known,
    )
    points = pred.losses.array.copy()
    positions = {name: j for j, name in enumerate(pred.scenario_ids)}
    for name, actual in refinement.exact_losses:
        points[positions[name]] = actual
    return SurrogateRiskEstimate(pred, weighted_var_es(points, holdout.weights, level), refinement, _token=_FIT_TOKEN)


__all__ = ["ResolvedSurrogateBook", "GradientLossSurrogate", "SurrogatePrediction",
           "SurrogateRiskEstimate", "fit_gradient_loss_surrogate", "refine_surrogate_tail"]
