"""Bounded stochastic path valuation for the original EUR/USD CCS contracts.

The implementation uses exact Gaussian exponential moments under the supplied
EUR domestic account measure. FX reset amounts and at-par index coupons stay
path dependent through their fixing dates. Projection curves and fixing data
are bound to the pinned raw Exposure inputs. Native scenario-date FX settlement
parity remains gated because supplied paths carry no scenario yield curves.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import exp, isfinite
from types import MappingProxyType
from pathlib import Path
from typing import Mapping

import numpy as np
import QuantLib as ql

from ingot.curve_views import curve_fingerprint
from ingot.market_builders.exposure_assembly import (ExposureMarketAssembly,
    _PINNED_FIXINGS_SHA256)
from ingot.market_builders.exposure_usd import ExposureUsdSources
from ingot.market_builders.exposure_usd6m import build_exposure_usd6m_closure
from ingot.scenario_identity import ScenarioIdentity
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths
from ingot.simulation.domestic_transition import (DomesticGaussianSpec,
    domestic_transition, innovation_cross_covariance)
from ingot.simulation.lgm import DiscountCurve, LGM1F, parameter_fingerprint
from ingot.simulation.multicurrency import MultiCcyLgmParams, model_spec_fingerprint
from ingot.products.ore_ccs_contract import (CCSCoupon, CCSContractBook,
    CCSPrincipalEvent, _CONVENTIONS_SHA256, _PORTFOLIO_SHA256)


class ExposureCCSPathError(ValueError):
    """The source CCS or supplied path set is outside the bounded route."""


@dataclass(frozen=True, slots=True)
class CCSCashflowPathLedger:
    trade_id: str
    flow_id: str
    kind: str
    payment_date: date
    currency: str
    local_amount: np.ndarray
    paid_amount_eur: np.ndarray

    def __post_init__(self) -> None:
        for name in ("local_amount", "paid_amount_eur"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.ndim != 1 or not np.isfinite(value).all():
                raise ValueError(f"{name} must be a finite path vector")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if self.local_amount.shape != self.paid_amount_eur.shape:
            raise ValueError("local and EUR paid flow path axes differ")


@dataclass(frozen=True)
class ExposureCCSPathValues:
    dates: tuple[date, ...]
    identity: ScenarioIdentity
    marks_eur: Mapping[str, np.ndarray]
    paid_eur: Mapping[str, np.ndarray]
    ledger: tuple[CCSCashflowPathLedger, ...]
    model_spec_fingerprint: str
    model_fingerprints: tuple[str, str]
    curve_fingerprints: tuple[str, str]
    projection_curve_fingerprints: tuple[tuple[str, str], ...]
    path_arrays_fingerprint: str
    domestic_deflator: np.ndarray
    source_sha256: tuple[tuple[str, str], ...]
    scope: str = "source_ccs_gaussian_path_exposure_no_native_xva_acceptance"

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.identity.path_ids))
        for name in ("marks_eur", "paid_eur"):
            values = {}
            for key, array in getattr(self, name).items():
                frozen = np.array(array, dtype=float, copy=True)
                if frozen.shape != shape or not np.isfinite(frozen).all():
                    raise ValueError(f"{name}[{key}] must be finite [date,path] values")
                frozen.setflags(write=False)
                values[key] = frozen
            object.__setattr__(self, name, MappingProxyType(values))
        if (not self.dates or self.identity.clock_reference_date != self.dates[0]
                or self.identity.measure != DOMESTIC_BANK_ACCOUNT
                or len(self.model_fingerprints) != 2 or len(self.curve_fingerprints) != 2
                or len(self.projection_curve_fingerprints) != 3
                or {key for key, _ in self.projection_curve_fingerprints} != {
                    "EUR-EURIBOR-3M", "EUR-EURIBOR-6M", "USD-LIBOR-6M"}
                or not self.model_spec_fingerprint or len(self.path_arrays_fingerprint) != 64
                or set(self.marks_eur) != set(self.paid_eur)):
            raise ValueError("CCS path values require the source domestic identity")
        deflator = np.array(self.domestic_deflator, dtype=float, copy=True)
        if deflator.shape != shape or not np.isfinite(deflator).all() or np.any(deflator <= 0):
            raise ValueError("CCS result requires its original positive domestic deflator")
        deflator.setflags(write=False)
        object.__setattr__(self, "domestic_deflator", deflator)
        if any(len(row.local_amount) != len(self.identity.path_ids)
               or len(row.paid_amount_eur) != len(self.identity.path_ids)
               for row in self.ledger):
            raise ValueError("CCS event ledger path axis differs from identity")

    def deflated_gain(self, trade_id: str, paths: DomesticGaussianPaths) -> np.ndarray:
        if (paths.identity != self.identity or paths.grid.calendar_dates != self.dates
                or paths.model_spec_fingerprint != self.model_spec_fingerprint
                or paths.model_fingerprints != self.model_fingerprints
                or paths.curve_fingerprints != self.curve_fingerprints
                or _path_arrays_fingerprint(paths) != self.path_arrays_fingerprint
                or trade_id not in self.marks_eur):
            raise ValueError("CCS gains require the exact priced path arrays and original domestic account")
        gain = self.marks_eur[trade_id] * self.domestic_deflator
        gain = gain + np.cumsum(self.paid_eur[trade_id] * self.domestic_deflator, axis=0)
        gain.setflags(write=False)
        return gain


_FX_WEIGHT = np.array((0.0, 0.0, 1.0, -1.0, 1.0))


def _path_arrays_fingerprint(paths: DomesticGaussianPaths) -> str:
    digest = sha256()
    for name in ("rate_domestic", "rate_foreign", "log_domestic_account",
                 "log_foreign_account", "log_fx_spot"):
        values = np.ascontiguousarray(getattr(paths, name), dtype=np.float64)
        digest.update(name.encode("ascii"))
        digest.update(repr(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def _qd(day: date) -> ql.Date:
    return ql.Date.from_date(day)


def _py(day: ql.Date) -> date:
    return date(day.year(), day.month(), day.dayOfMonth())


def _index(name: str):
    constructors = {"EUR-EURIBOR-3M": ql.Euribor3M,
                    "EUR-EURIBOR-6M": ql.Euribor6M,
                    "USD-LIBOR-6M": lambda: ql.USDLibor(ql.Period("6M"))}
    try:
        return constructors[name]()
    except KeyError as exc:
        raise ExposureCCSPathError(f"unsupported floating index {name}") from exc


def _source_fixings(source_market: ExposureMarketAssembly
                    ) -> tuple[dict[tuple[str, date], float], str, Path]:
    input_dir = (source_market.entrypoint.parent / "../../Input").resolve()
    path = input_dir / "fixings_20160205.txt"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExposureCCSPathError("pinned Exposure fixing file is unavailable") from exc
    digest = sha256(raw).hexdigest()
    if (digest != _PINNED_FIXINGS_SHA256
            or source_market.source_sha256.get("fixingDataFile") != digest):
        raise ExposureCCSPathError("Exposure historical fixings differ from pinned raw source")
    result = {}
    for line in raw.decode("utf-8").splitlines():
        fields = line.split()
        if len(fields) != 3 or fields[1] not in {
                "EUR-EURIBOR-3M", "EUR-EURIBOR-6M", "USD-LIBOR-6M",
                "FX-ECB-EUR-USD"}:
            continue
        try:
            key = (fields[1], date.fromisoformat(fields[0]))
            value = float(fields[2])
        except ValueError as exc:
            raise ExposureCCSPathError("malformed pinned historical fixing") from exc
        if key in result or key[1] > source_market.asof or not isfinite(value):
            raise ExposureCCSPathError(f"duplicate, future or invalid raw fixing {key}")
        result[key] = value
    return result, digest, path


def _build_spec(models: MultiCcyLgmParams,
                curves: Mapping[str, DiscountCurve]) -> DomesticGaussianSpec:
    domestic, foreign, pair = "EUR", "USD", "USD/EUR"
    labels = tuple([f"IR:{c}" for c in sorted(models.ir_params)]
                   + [f"FX:{p}" for p in sorted(models.fx_vols)])
    order = (labels.index("IR:EUR"), labels.index("IR:USD"), labels.index("FX:USD/EUR"))
    corr = tuple(tuple(models.correlation[i][j] for j in order) for i in order)
    knots, vols = models.fx_vols[pair]
    return DomesticGaussianSpec(models.ir_params[domestic], models.ir_params[foreign],
                                curves[domestic], curves[foreign], knots, vols, corr)


def _validate(book: CCSContractBook, paths: DomesticGaussianPaths,
              models: MultiCcyLgmParams, curves: Mapping[str, DiscountCurve],
              projections: Mapping[str, DiscountCurve], initial_fx_spot: float,
              source_market: ExposureMarketAssembly
              ) -> tuple[dict[date, int], DomesticGaussianSpec,
                         dict[tuple[str, date], float], tuple[tuple[str, str], ...], str]:
    if (set(models.ir_params) != {"EUR", "USD"} or set(models.fx_vols) != {"USD/EUR"}
            or paths.identity.measure != DOMESTIC_BANK_ACCOUNT
            or paths.domestic_currency != "EUR" or paths.foreign_currency != "USD"
            or paths.fx_pair != "USD/EUR" or set(curves) != {"EUR", "USD"}
            or set(projections) != {"EUR-EURIBOR-3M", "EUR-EURIBOR-6M", "USD-LIBOR-6M"}):
        raise ExposureCCSPathError("original EUR/USD CCS and domestic EUR/USD paths are required")
    expected = {"CCSwap": (105, 4), "XCCY_Swap_EUR_USD": (40, 4),
                "XCCY_Swap_EUR_USD_RESET": (40, 42)}
    if (len(book.contracts) != 3
            or len({c.trade_id for c in book.contracts}) != 3
            or {c.trade_id: (len(c.coupons), len(c.principal_events)) for c in book.contracts} != expected):
        raise ExposureCCSPathError("the pinned three-trade Exposure CCS contract book is required")
    if (book.source_sha256 != _PORTFOLIO_SHA256
            or book.fx_convention_sha256 != _CONVENTIONS_SHA256):
        raise ExposureCCSPathError("the pinned ORE Exposure CCS source hashes are required")
    if (source_market.entrypoint.stem != "ore_ccs"
            or source_market.asof != paths.grid.calendar_dates[0]
            or source_market.source_sha256.get("portfolioFile") != book.source_sha256
            or source_market.source_sha256.get("conventionsFile") != book.fx_convention_sha256):
        raise ExposureCCSPathError("pinned raw Exposure CCS market inputs are required")
    expected_missing = ("pricing:IndexForwardingCurves:USD-LIBOR-6M:Yield/USD/USD6M",)
    if source_market.roles["pricing"].missing != expected_missing:
        raise ExposureCCSPathError("Exposure CCS selected pricing dependencies differ")
    observed_fixings, fixing_source_sha256, _ = _source_fixings(source_market)
    if (paths.model_spec_fingerprint != model_spec_fingerprint(models)
            or paths.model_fingerprints != tuple(parameter_fingerprint(models.ir_params[c])
                                                   for c in ("EUR", "USD"))):
        raise ExposureCCSPathError("supplied paths differ from the explicit two-LGM/FX model")
    dates, times = paths.grid.calendar_dates, paths.grid.model_times
    if (paths.grid.model_clock != "ACT/365F" or dates[0] != curves["EUR"].reference_date
            or dates[0] != curves["USD"].reference_date
            or paths.identity.measure_currency != "EUR"):
        raise ExposureCCSPathError("scenario clock or domestic measure differs from source")
    for i, currency in enumerate(("EUR", "USD")):
        curve = curves[currency]
        if (curve.reference_date != dates[0] or curve.day_counter != "ACT/365F"
                or paths.curve_fingerprints[i] != curve_fingerprint(curve, dates, times)):
            raise ExposureCCSPathError(f"{currency} source discount curve differs from paths")
        param = models.ir_params[currency]
        if param.model_reference_date not in {None, dates[0]}:
            raise ExposureCCSPathError(f"{currency} LGM reference date differs from paths")
    for key, curve in projections.items():
        if curve.reference_date != dates[0] or curve.day_counter != "ACT/365F":
            raise ExposureCCSPathError(f"{key} projection curve clock differs from paths")
    if (not isfinite(initial_fx_spot) or initial_fx_spot <= 0
            or not np.allclose(paths.fx_spot[0], initial_fx_spot, rtol=0, atol=1e-12)
            or not np.isclose(initial_fx_spot,
                              source_market.roles["pricing"].local_to_eur("USD"),
                              rtol=0, atol=1e-12)):
        raise ExposureCCSPathError("path FX must be EUR per USD and match the declared source spot")
    source_discounts = source_market.roles["pricing"].discount_curves
    projection_source = dict(source_market.roles["pricing"].index_curves)
    input_dir = (source_market.entrypoint.parent / "../../Input").resolve()
    usd6 = build_exposure_usd6m_closure(ExposureUsdSources(
        input_dir / "curveconfig.xml", input_dir / "conventions.xml",
        input_dir / "market_20160205.txt", source_market.asof))
    projection_source["USD-LIBOR-6M"] = usd6.usd6m
    fx_calendar = ql.JointCalendar(ql.TARGET(),
        ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom())
    projection_dates = set(dates)
    projection_dates.add(_py(fx_calendar.advance(fx_calendar.adjust(_qd(dates[0])),
                                                 2, ql.Days)))
    for contract in book.contracts:
        for coupon in contract.coupons:
            if (coupon.payment_date <= dates[0] or coupon.index is None
                    or coupon.fixing_date is None or coupon.fixing_date <= dates[0]):
                continue
            index = _index(coupon.index)
            fixing = _qd(coupon.fixing_date)
            value_date = index.valueDate(fixing)
            end_date = index.fixingCalendar().advance(
                index.fixingCalendar().advance(_qd(coupon.accrual_end), -2, ql.Days),
                index.fixingDays(), ql.Days)
            projection_dates.update((_py(value_date), _py(end_date)))
        for event in contract.principal_events:
            if (event.payment_date > dates[0] and event.reset_notional is not None
                    and event.reset_notional.fixing_date > dates[0]):
                fixing = _qd(event.reset_notional.fixing_date)
                projection_dates.add(_py(fx_calendar.advance(fixing, 2, ql.Days)))
    projection_dates_tuple = tuple(sorted(projection_dates))
    for currency in ("EUR", "USD"):
        source_curve = source_discounts[currency]
        for day in projection_dates_tuple:
            time = curves[currency].time_from_date(day)
            expected_df = float(source_curve.discount(_qd(day)))
            actual_df = float(curves[currency].discount(time))
            if not np.isclose(actual_df, expected_df, rtol=1e-10, atol=1e-12):
                raise ExposureCCSPathError(
                    f"{currency} path discount curve differs from pinned raw market at {day}")
    projection_fingerprints = []
    for key, curve in sorted(projections.items()):
        source_curve = projection_source[key]
        if (curve.reference_date != dates[0] or curve.day_counter != "ACT/365F"
                or source_curve.referenceDate() != _qd(dates[0])):
            raise ExposureCCSPathError(f"{key} projection curve clock differs from pinned source")
        for day in projection_dates_tuple:
            time = curve.time_from_date(day)
            expected_df = float(source_curve.discount(_qd(day)))
            actual_df = float(curve.discount(time))
            if not np.isclose(actual_df, expected_df, rtol=1e-10, atol=1e-12):
                raise ExposureCCSPathError(
                    f"{key} projection differs from pinned raw market at {day}")
        fingerprint = curve_fingerprint(
            curve, projection_dates_tuple,
            tuple(curve.time_from_date(day) for day in projection_dates_tuple))
        projection_fingerprints.append((key, fingerprint))
    date_index = {day: i for i, day in enumerate(dates)}
    needed = {dates[0]}
    for contract in book.contracts:
        for coupon in contract.coupons:
            if coupon.payment_date <= dates[0]:
                continue
            needed.update(day for day in (coupon.accrual_start, coupon.accrual_end,
                                          coupon.payment_date) if day > dates[0])
            if coupon.fixing_date is not None and coupon.fixing_date > dates[0]:
                needed.add(coupon.fixing_date)
            if coupon.reset_notional is not None and coupon.reset_notional.fixing_date > dates[0]:
                needed.add(coupon.reset_notional.fixing_date)
            elif coupon.reset_notional is not None:
                key = (coupon.reset_notional.source_fx_index, coupon.reset_notional.fixing_date)
                if key not in observed_fixings:
                    raise ExposureCCSPathError(f"missing historical FX reset fixing {key}")
        for event in contract.principal_events:
            if event.payment_date <= dates[0]:
                continue
            needed.add(event.payment_date)
            if event.reset_notional is not None and event.reset_notional.fixing_date > dates[0]:
                needed.add(event.reset_notional.fixing_date)
            elif event.reset_notional is not None:
                key = (event.reset_notional.source_fx_index, event.reset_notional.fixing_date)
                if key not in observed_fixings:
                    raise ExposureCCSPathError(f"missing historical FX reset fixing {key}")
    if not needed.issubset(date_index):
        missing = sorted(needed - date_index.keys())
        raise ExposureCCSPathError(f"scenario grid omits required CCS event dates: {missing[:4]}")
    for contract in book.contracts:
        for coupon in contract.coupons:
            if (coupon.payment_date > dates[0] and coupon.index is not None
                    and coupon.fixing_date is not None and coupon.fixing_date <= dates[0]
                    and (coupon.index, coupon.fixing_date) not in observed_fixings):
                raise ExposureCCSPathError(
                    f"missing historical index fixing {(coupon.index, coupon.fixing_date)}")
    return (date_index, _build_spec(models, curves), observed_fixings,
            tuple(projection_fingerprints), fixing_source_sha256)


def _projection_rate_terms(coupon: CCSCoupon, projection: DiscountCurve,
                           discount: DiscountCurve, model: LGM1F,
                           model_time: float) -> tuple[float, float, float]:
    if coupon.index is None or coupon.fixing_date is None:
        raise ExposureCCSPathError("floating coupon index and fixing date are required")
    index = _index(coupon.index)
    fixing = _qd(coupon.fixing_date)
    value_date = index.valueDate(fixing)
    # ORE and the source Exposure legs use a two business day coupon fixing lag.
    next_fixing = index.fixingCalendar().advance(_qd(coupon.accrual_end), -2, ql.Days)
    projection_end = index.fixingCalendar().advance(
        next_fixing, index.fixingDays(), ql.Days)
    value = date(value_date.year(), value_date.month(), value_date.dayOfMonth())
    end = date(projection_end.year(), projection_end.month(), projection_end.dayOfMonth())
    vt, et = projection.time_from_date(value), projection.time_from_date(end)
    if not (model_time <= vt < et) or coupon.fixing_date > value:
        raise ExposureCCSPathError("at-par index projection dates are not ordered")
    tau = index.dayCounter().yearFraction(value_date, projection_end)
    if tau <= 0:
        raise ExposureCCSPathError("at-par index accrual is nonpositive")
    hv, he = model.H(vt), model.H(et)
    fixing_time = discount.time_from_date(coupon.fixing_date)
    a = (projection.discount(vt) / projection.discount(et)
         * exp(0.5 * (he * he - hv * hv) * model.zeta(fixing_time)))
    return a, he - hv, tau


class _MomentCache:
    def __init__(self, spec: DomesticGaussianSpec, paths: DomesticGaussianPaths,
                 reset_adjustments: Mapping[date, float]):
        self.spec, self.paths = spec, paths
        self.reset_adjustments = reset_adjustments
        date_index = {day: i for i, day in enumerate(paths.grid.calendar_dates)}
        self.reset_adjustments_by_time = {
            paths.grid.model_times[date_index[day]]: value
            for day, value in reset_adjustments.items() if day in date_index}
        self.transitions = {}
        self.cross = {}
        self.models = {"EUR": LGM1F(spec.domestic), "USD": LGM1F(spec.foreign)}

    def _transition(self, t: float, end: float):
        key = (t, end)
        if key not in self.transitions:
            self.transitions[key] = domestic_transition(self.spec, t, end, 0.0, 0.0)
        return self.transitions[key]

    def _cov(self, t: float, end_a: float, wa: np.ndarray,
             end_b: float, wb: np.ndarray) -> float:
        key = (t, end_a, end_b)
        if key not in self.cross:
            self.cross[key] = np.asarray(innovation_cross_covariance(
                self.spec, t, end_a, t, end_b))
        return float(wa @ self.cross[key] @ wb)

    def expectation(self, row: int, terms: Mapping[tuple[str, float], float]) -> np.ndarray:
        """Pathwise E[exp(sum(coeff * Gaussian endpoint)) | state at grid row]."""
        t = self.paths.grid.model_times[row]
        xd, xf = self.paths.rate_domestic[row], self.paths.rate_foreign[row]
        logfx = self.paths.log_fx_spot[row]
        variables = []
        for (kind, end), coefficient in terms.items():
            if abs(coefficient) < 1e-16:
                continue
            if end <= t:
                raise ExposureCCSPathError("known Gaussian fixing must be factored from the expectation")
            moment = self._transition(t, end)
            covariance = np.asarray(moment.covariance)
            if kind == "EUR_RATE":
                weight = np.array((1., 0., 0., 0., 0.))
                mean = xd + moment.mean[0]
            elif kind == "USD_RATE":
                weight = np.array((0., 1., 0., 0., 0.))
                mean = xf + moment.mean[1]
            elif kind in {"FX", "FX_RESET"}:
                weight = _FX_WEIGHT
                hd = self.spec.domestic
                hf = self.spec.foreign
                md, mf = self.models["EUR"], self.models["USD"]
                mean = (logfx + moment.mean[2] - moment.mean[3] + moment.mean[4]
                        - 0.5 * covariance[4, 4]
                        + (md.H(end) - md.H(t)) * xd
                        - (mf.H(end) - mf.H(t)) * xf)
                if kind == "FX_RESET":
                    mean += np.log(self.reset_adjustments_by_time[end])
            elif kind == "DOMESTIC_ACCOUNT":
                weight = np.array((0., 0., 1., 0., 0.))
                mean = (moment.mean[2]
                        + (self.models["EUR"].H(end)-self.models["EUR"].H(t))*xd)
            else:
                raise ExposureCCSPathError(f"unsupported Gaussian moment variable {kind}")
            variables.append((kind, end, weight, coefficient, mean, covariance))
        if not variables:
            return np.ones(len(self.paths.identity.path_ids))
        log_mean = np.zeros(len(self.paths.identity.path_ids))
        variance = 0.0
        for _, _, _, coefficient, mean, _ in variables:
            log_mean += coefficient * mean
        for i, (kind_a, end_a, wa, ca, _, cov_a) in enumerate(variables):
            for j, (kind_b, end_b, wb, cb, _, _) in enumerate(variables):
                cov = (float(wa @ cov_a @ wb) if end_a == end_b
                       else self._cov(t, end_a, wa, end_b, wb))
                variance += ca * cb * cov
        result = np.exp(log_mean + 0.5 * variance)
        if not np.isfinite(result).all():
            raise ExposureCCSPathError("nonfinite conditional CCS exponential moment")
        return result


def _event_rate(coupon: CCSCoupon, row: int, date_index: Mapping[date, int],
                paths: DomesticGaussianPaths, projection: DiscountCurve,
                discount: DiscountCurve, model: LGM1F,
                observed: Mapping[tuple[str, date], float],
                terms_cache: dict[str, tuple[float, float, float]]) -> np.ndarray | float:
    if coupon.fixed_rate is not None:
        return coupon.fixed_rate
    if coupon.index is None or coupon.fixing_date is None:
        raise ExposureCCSPathError("source floating coupon lost its index fixing")
    asof, day = paths.grid.calendar_dates[0], paths.grid.calendar_dates[row]
    if coupon.fixing_date <= asof:
        return float(observed[coupon.index, coupon.fixing_date])
    if day >= coupon.fixing_date:
        fixing_row = date_index[coupon.fixing_date]
        fixing_time = paths.grid.model_times[fixing_row]
        key = f"{coupon.trade_id}:{coupon.leg_no}:{coupon.number}"
        if key not in terms_cache:
            terms_cache[key] = _projection_rate_terms(coupon, projection, discount,
                                                       model, fixing_time)
        a, b, tau = terms_cache[key]
        state = (paths.rate_domestic if coupon.currency == "EUR"
                 else paths.rate_foreign)[fixing_row]
        return (a * np.exp(b * state) - 1.0) / tau
    return None


def _fx_reset_adjustments(book: CCSContractBook,
                          curves: Mapping[str, DiscountCurve],
                          asof: date) -> dict[date, float]:
    """Align the t0 model spot with ORE's fixing-date/value-date convention.

    The correction uses pinned as-of USD/EUR source curves. A scenario-date ORE
    fixing comparison needs scenario discount curves, which domestic path objects
    do not carry; this frozen correction does not claim that parity.
    """
    calendar = ql.JointCalendar(ql.TARGET(),
        ql.UnitedStates(ql.UnitedStates.Settlement), ql.UnitedKingdom())
    reference = _qd(asof)
    spot_value = calendar.advance(calendar.adjust(reference), 2, ql.Days)
    def ratio(day: ql.Date) -> float:
        domestic = curves["EUR"].discount(curves["EUR"].time_from_date(
            date(day.year(), day.month(), day.dayOfMonth())))
        foreign = curves["USD"].discount(curves["USD"].time_from_date(
            date(day.year(), day.month(), day.dayOfMonth())))
        return foreign / domestic
    spot_ratio = ratio(spot_value)
    result = {}
    reset_dates = {coupon.reset_notional.fixing_date
                   for contract in book.contracts for coupon in contract.coupons
                   if coupon.reset_notional is not None}
    reset_dates.update(event.reset_notional.fixing_date
                       for contract in book.contracts for event in contract.principal_events
                       if event.reset_notional is not None)
    for fixing_day in reset_dates:
        fixing = _qd(fixing_day)
        value_day = calendar.advance(fixing, 2, ql.Days)
        result[fixing_day] = ratio(value_day) / (spot_ratio * ratio(fixing))
        if not isfinite(result[fixing_day]) or result[fixing_day] <= 0:
            raise ExposureCCSPathError("invalid source FX reset settlement adjustment")
    return result


def price_exposure_ccs_paths(
    book: CCSContractBook, paths: DomesticGaussianPaths,
    models: MultiCcyLgmParams, discount_curves: Mapping[str, DiscountCurve],
    projection_curves: Mapping[str, DiscountCurve], *, initial_fx_spot: float,
    source_market: ExposureMarketAssembly,
) -> ExposureCCSPathValues:
    """Price source CCS flows pathwise under the EUR domestic bank account.

    Marks are exact conditional Gaussian exponential moments for the supplied
    LGM/FX model and the source at-par coupon rule. FX reset coupons retain the
    covariance between their reset fixing, index fixing and payment numeraire.
    The result is a path valuation diagnostic; it does not calculate CVA/XVA.
    """
    indices, spec, observed_fixings, projection_fingerprints, fixing_source_sha256 = _validate(
        book, paths, models, discount_curves, projection_curves, initial_fx_spot,
        source_market)
    dates, times = paths.grid.calendar_dates, paths.grid.model_times
    asof = dates[0]
    reset_adjustments = _fx_reset_adjustments(book, discount_curves, asof)
    moment_cache = _MomentCache(spec, paths, reset_adjustments)
    lgm = {"EUR": LGM1F(models.ir_params["EUR"]),
           "USD": LGM1F(models.ir_params["USD"])}
    marks = {contract.trade_id: np.zeros(paths.log_fx_spot.shape) for contract in book.contracts}
    paid = {contract.trade_id: np.zeros(paths.log_fx_spot.shape) for contract in book.contracts}
    ledger: list[CCSCashflowPathLedger] = []
    rate_terms: dict[str, tuple[float, float, float]] = {}

    def fx_at_reset(reset, row: int) -> np.ndarray | None:
        if reset is None:
            return None
        if reset.fixing_date <= asof:
            source = float(observed_fixings[reset.source_fx_index, reset.fixing_date])
            if source <= 0:
                raise ExposureCCSPathError("historical source FX fixing must be positive")
            return np.full(len(paths.identity.path_ids), 1.0/source)
        if dates[row] >= reset.fixing_date:
            return (paths.fx_spot[indices[reset.fixing_date]]
                    * reset_adjustments[reset.fixing_date])
        return None

    def add_expected_mark(trade_id: str, pay_date: date, currency: str, row: int,
                          coupon: CCSCoupon | None = None,
                          event: CCSPrincipalEvent | None = None) -> None:
        day, t = dates[row], times[row]
        pay_t = times[indices[pay_date]]
        base_terms: dict[tuple[str, float], float] = {("DOMESTIC_ACCOUNT", pay_t): -1.0}
        if currency == "USD":
            base_terms[("FX", pay_t)] = base_terms.get(("FX", pay_t), 0.0) + 1.0
        elif currency != "EUR":
            raise ExposureCCSPathError(f"unsupported CCS cashflow currency {currency}")

        reset = coupon.reset_notional if coupon is not None else (
            event.reset_notional if event is not None else None)
        reset_value = fx_at_reset(reset, row)
        if reset is None:
            notional_factor = (coupon.fixed_notional if coupon is not None
                               and coupon.fixed_notional is not None else 1.0)
            reset_fix_time = None
        elif reset_value is not None:
            notional_factor = reset.foreign_amount * reset_value
            reset_fix_time = None
        else:
            notional_factor = reset.foreign_amount
            reset_fix_time = times[indices[reset.fixing_date]]
            base_terms[("FX_RESET", reset_fix_time)] = base_terms.get(
                ("FX_RESET", reset_fix_time), 0.0) + 1.0

        if event is not None:
            direction = event.leg_direction * (-1.0 if event.payer else 1.0)
            if event.fixed_notional is not None:
                notional_factor = direction * event.fixed_notional
            else:
                notional_factor *= direction
            marks[trade_id][row] += notional_factor * moment_cache.expectation(row, base_terms)
            return

        assert coupon is not None
        sign = -1.0 if coupon.payer else 1.0
        if coupon.fixed_rate is not None:
            coupon_value = coupon.fixed_rate + coupon.spread
            marks[trade_id][row] += (sign * notional_factor * coupon.accrual * coupon_value
                                      * moment_cache.expectation(row, base_terms))
            return
        if coupon.index is None or coupon.fixing_date is None:
            raise ExposureCCSPathError("source floating coupon is incomplete")
        rate_value = _event_rate(coupon, row, indices, paths,
                                 projection_curves[coupon.index],
                                 discount_curves[coupon.currency], lgm[coupon.currency],
                                 observed_fixings, rate_terms)
        if rate_value is not None:
            marks[trade_id][row] += (sign * notional_factor * coupon.accrual
                * (rate_value + coupon.spread) * moment_cache.expectation(row, base_terms))
            return
        fixing_t = times[indices[coupon.fixing_date]]
        key = f"{coupon.trade_id}:{coupon.leg_no}:{coupon.number}"
        if key not in rate_terms:
            rate_terms[key] = _projection_rate_terms(
                coupon, projection_curves[coupon.index], discount_curves[coupon.currency],
                lgm[coupon.currency], fixing_t)
        a, b, tau = rate_terms[key]
        rate_kind = "EUR_RATE" if coupon.currency == "EUR" else "USD_RATE"
        rate_terms_plus = dict(base_terms)
        rate_terms_plus[(rate_kind, fixing_t)] = b
        first = moment_cache.expectation(row, rate_terms_plus)
        second = moment_cache.expectation(row, base_terms)
        marks[trade_id][row] += (sign * notional_factor * coupon.accrual
            * (a / tau * first + (coupon.spread - 1.0/tau) * second))

    for contract in book.contracts:
        for coupon in contract.coupons:
            if coupon.payment_date <= asof:
                continue
            pay_row = indices[coupon.payment_date]
            rate_value = _event_rate(coupon, pay_row, indices, paths,
                                     projection_curves[coupon.index] if coupon.index else discount_curves[coupon.currency],
                                     discount_curves[coupon.currency], lgm[coupon.currency],
                                     observed_fixings, rate_terms)
            if rate_value is None:
                raise ExposureCCSPathError("payment grid precedes the source coupon fixing")
            if isinstance(rate_value, np.ndarray):
                coupon_rate = rate_value
            else:
                coupon_rate = np.full(len(paths.identity.path_ids), float(rate_value))
            reset_value = fx_at_reset(coupon.reset_notional, pay_row)
            notional = (np.full(len(paths.identity.path_ids), coupon.fixed_notional)
                        if coupon.reset_notional is None else
                        coupon.reset_notional.foreign_amount * reset_value)
            if notional is None:
                raise ExposureCCSPathError("coupon payment lacks a resolved reset fixing")
            local = (-1.0 if coupon.payer else 1.0) * notional * coupon.accrual * (
                coupon_rate + coupon.spread)
            fx_payment = paths.fx_spot[pay_row] if coupon.currency == "USD" else 1.0
            eur_amount = local * fx_payment
            paid[contract.trade_id][pay_row] += eur_amount
            ledger.append(CCSCashflowPathLedger(contract.trade_id,
                f"{contract.trade_id}:{coupon.leg_no}:{coupon.number}:coupon", "coupon",
                coupon.payment_date, coupon.currency, local, eur_amount))
            for row in range(pay_row):
                add_expected_mark(contract.trade_id, coupon.payment_date,
                                  coupon.currency, row, coupon=coupon)
        for event in contract.principal_events:
            if event.payment_date <= asof:
                continue
            pay_row = indices[event.payment_date]
            reset_value = fx_at_reset(event.reset_notional, pay_row)
            if event.fixed_notional is not None:
                local = np.full(len(paths.identity.path_ids), event.signed_amount())
            else:
                if reset_value is None:
                    raise ExposureCCSPathError("principal payment lacks a resolved reset fixing")
                direction = event.leg_direction * (-1.0 if event.payer else 1.0)
                local = direction * event.reset_notional.foreign_amount * reset_value
            fx_payment = paths.fx_spot[pay_row] if event.currency == "USD" else 1.0
            eur_amount = local * fx_payment
            paid[contract.trade_id][pay_row] += eur_amount
            ledger.append(CCSCashflowPathLedger(contract.trade_id, event.event_id,
                "principal", event.payment_date, event.currency, local, eur_amount))
            for row in range(pay_row):
                add_expected_mark(contract.trade_id, event.payment_date, event.currency,
                                  row, event=event)

    return ExposureCCSPathValues(dates, paths.identity, marks, paid, tuple(ledger),
        paths.model_spec_fingerprint, paths.model_fingerprints, paths.curve_fingerprints,
        projection_fingerprints, _path_arrays_fingerprint(paths), paths.domestic_deflator,
        tuple(sorted({**source_market.source_sha256,
                      "portfolio_ccs.xml": book.source_sha256,
                      "fx_conventions.xml": book.fx_convention_sha256,
                      "fixings_20160205.txt": fixing_source_sha256}.items())))
