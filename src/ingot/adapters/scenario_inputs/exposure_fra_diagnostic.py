"""Pricing-only ledger for the unchanged pinned Exposure FRA portfolio."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.ore_exposure_simulation_market import ExposureSimulationMarket
from ingot.products.fra import fra_settlement_amount
from ingot.cashflows.amounts import discounted_cashflow_value, signed_coupon_amount
from ingot.cashflows.overnight import log_discount_growth, simple_rate_from_log_growth


class ExposureFraPricingError(ValueError):
    """The pinned deterministic portfolio cannot be priced from its market."""


@dataclass(frozen=True)
class ExposureFraCashflow:
    trade_id: str
    leg_number: int
    payment_date: date
    accrual_start: date
    accrual_end: date
    currency: str
    amount_local: float
    discount_factor: float
    fx_local_to_eur: float
    present_value_eur: float
    fixing_date: date | None = None
    projected_rate: float | None = None


@dataclass(frozen=True)
class ExposureFraPricingDiagnostic:
    market: ExposureMarketAssembly
    cashflows: tuple[ExposureFraCashflow, ...]
    npv_eur: Mapping[str, float]
    max_independent_rate_residual: float
    unfulfilled_analytics: tuple[str, ...]
    scope: str = "deterministic_pricing_only_original_ore_xml_requests_curves_simulation_xva"
    simulation_market: ExposureSimulationMarket | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "npv_eur", MappingProxyType(dict(self.npv_eur)))
        if self.simulation_market is not None:
            if (self.simulation_market.asof != self.market.asof
                    or not self.simulation_market.source_sha256
                    or set(self.simulation_market.source_curve_fingerprints) != {
                        "discount:EUR", "discount:USD", "index:EUR-EURIBOR-6M", "index:USD-FedFunds"
                    }):
                raise ValueError("sampled FRA valuation market is incomplete or mismatched")

    @property
    def curve_kind(self) -> str:
        return "source_resampled_simulation_t0" if self.simulation_market else "ordinary_pricing"

    @property
    def asof(self) -> date:
        """Resolved ORE valuation clock used by the supplied-path adapter."""
        return self.market.asof

    @property
    def valuation_role(self):
        return self.simulation_market.selected_role if self.simulation_market else self.market.roles["pricing"]

    @property
    def valuation_digest(self) -> str:
        """Bind raw source bytes, valuation basis, sampled curve values and priced rows."""
        basis = self.simulation_market
        sampled_inputs = None
        if basis is not None:
            role = basis.selected_role
            curves = []
            for label, mapping in (("discount", role.discount_curves),
                                   ("index", role.index_curves)):
                for name, curve in sorted(mapping.items()):
                    node_dates = tuple(curve.dates())
                    dates = tuple((day.year(), day.month(), day.dayOfMonth())
                                  for day in node_dates)
                    discounts = tuple(float(curve.discount(day)) for day in node_dates)
                    reference = curve.referenceDate()
                    no_jump = ql.DiscountCurve(list(node_dates), list(discounts),
                                               curve.dayCounter(), ql.NullCalendar(),
                                               ql.LogLinear())
                    no_jump.enableExtrapolation()
                    last = max(row.payment_date for row in self.cashflows)
                    day = _pd(reference)
                    while day <= last:
                        qday = _qd(day)
                        actual, expected = curve.discount(qday), no_jump.discount(qday)
                        if not isfinite(actual) or abs(actual - expected) > 1e-12 * max(1.0, abs(expected)):
                            raise ExposureFraPricingError(
                                f"sampled {label}:{name} departs from no-jump log-linear pricing curve on {day}")
                        day += timedelta(days=1)
                    curves.append((label, name, type(curve).__name__,
                                   (reference.year(), reference.month(), reference.dayOfMonth()),
                                   dates, discounts, curve.dayCounter().name(),
                                   "source-sampled-LogLinearDiscount"))
            sampled_inputs = (tuple(curves), tuple(sorted(role.fx_spots.items())))
        payload = (tuple(sorted(self.market.source_sha256.items())), self.curve_kind,
                   basis.source_sha256 if basis else None,
                   tuple(sorted(basis.source_curve_fingerprints.items())) if basis else None,
                   sampled_inputs,
                   self.cashflows, tuple(sorted(self.npv_eur.items())))
        return sha256(repr(payload).encode("utf-8")).hexdigest()


def _qd(value: date) -> ql.Date:
    return ql.Date.from_date(value)


def _pd(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _raw_date(value: str) -> date:
    return date.fromisoformat(value) if "-" in value else date(int(value[:4]), int(value[4:6]), int(value[6:8]))


def _required(node: ET.Element, path: str) -> str:
    found = node.findall(path)
    if len(found) != 1 or not (found[0].text or "").strip():
        raise ExposureFraPricingError(f"required original FRA field {path} is missing or ambiguous")
    return found[0].text.strip()


def _forecast_rate(index: ql.InterestRateIndex, fixing: ql.Date,
                   projection: ql.YieldTermStructure) -> tuple[float, float]:
    if fixing < ql.Settings.instance().evaluationDate:
        raise ExposureFraPricingError(f"historical fixing {_pd(fixing)} requires supplied history")
    ql_rate = float(index.fixing(fixing, True))
    value = index.valueDate(fixing)
    maturity = index.maturityDate(value)
    tau = index.dayCounter().yearFraction(value, maturity)
    independent = (projection.discount(value) / projection.discount(maturity) - 1.0) / tau
    residual = abs(ql_rate - independent)
    if not isfinite(residual) or residual > 1e-10:
        raise ExposureFraPricingError(f"{index.name()} fixing differs from source DF forward: {residual}")
    return ql_rate, residual


def price_original_exposure_fra(ore_xml: Path, *, simulation_market_t0: bool = False) -> ExposureFraPricingDiagnostic:
    """Price the exact original four trades; do not execute its requested XVA."""
    market = assemble_exposure_market(ore_xml)
    if Path(ore_xml).stem != "ore_fra":
        raise ExposureFraPricingError("only the unchanged Exposure FRA entrypoint is supported")
    if simulation_market_t0:
        from ingot.adapters.ore_exposure_simulation_market import build_exposure_fra_simulation_market
        sampled_market = build_exposure_fra_simulation_market(market)
        pricing = sampled_market.selected_role
    else:
        sampled_market = None
        pricing = market.roles["pricing"]
    if pricing.missing:
        raise ExposureFraPricingError(f"pricing market dependencies missing: {pricing.missing}")
    root = ET.fromstring((market.entrypoint.parent / "portfolio_fra.xml").read_bytes())
    trades = root.findall("./Trade")
    if [(trade.get("id"), trade.findtext("TradeType")) for trade in trades] != [
            ("fra1", "ForwardRateAgreement"), ("averageOIS", "Swap"),
            ("averageOIS1", "Swap"), ("averageOIS2", "Swap")]:
        raise ExposureFraPricingError("original FRA trade set or order changed")
    old_date = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = _qd(market.asof)
    try:
        eur_discount = pricing.discount_curves["EUR"]
        usd_discount = pricing.discount_curves["USD"]
        eur_projection = pricing.index_curves["EUR-EURIBOR-6M"]
        usd_projection = pricing.index_curves["USD-FedFunds"]
        euribor = ql.Euribor6M(ql.YieldTermStructureHandle(eur_projection))
        fedfunds = ql.FedFunds(ql.YieldTermStructureHandle(usd_projection))
        usd_to_eur = pricing.local_to_eur("USD")
        rows: list[ExposureFraCashflow] = []
        residuals: list[float] = []
        fra = trades[0]
        data = fra.find("ForwardRateAgreementData")
        if data is None or _required(data, "Currency") != "EUR" or _required(data, "Index") != "EUR-EURIBOR-6M":
            raise ExposureFraPricingError("FRA currency or index changed")
        start, end = _qd(_raw_date(_required(data, "StartDate"))), _qd(_raw_date(_required(data, "EndDate")))
        if _required(data, "LongShort") != "Long":
            raise ExposureFraPricingError("FRA position changed")
        end = euribor.fixingCalendar().adjust(end, euribor.businessDayConvention())
        fixing = euribor.fixingDate(start)
        forward, residual = _forecast_rate(euribor, fixing, eur_projection)
        residuals.append(residual)
        tau = euribor.dayCounter().yearFraction(start, end)
        strike, notional = float(_required(data, "Strike")), float(_required(data, "Notional"))
        amount = fra_settlement_amount(notional, strike, forward, tau,
                                       long=True, settled_in_advance=True)
        df = eur_discount.discount(start)
        rows.append(ExposureFraCashflow("fra1", 0, _pd(start), _pd(start), _pd(end),
                                        "EUR", amount, df, 1.0,
                                        discounted_cashflow_value(amount, df),
                                        _pd(fixing), forward))
        calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
        for trade in trades[1:]:
            trade_id = trade.get("id")
            legs = trade.findall("./SwapData/LegData")
            if not legs or len(legs) > 2:
                raise ExposureFraPricingError(f"{trade_id} has unsupported leg count")
            for leg_number, leg in enumerate(legs):
                kind = _required(leg, "LegType")
                if _required(leg, "Currency") != "USD" or _required(leg, "PaymentConvention") != "MF":
                    raise ExposureFraPricingError(f"{trade_id} leg currency/payment convention changed")
                rules = leg.find("./ScheduleData/Rules")
                if rules is None or _required(rules, "Calendar") != "US" or _required(rules, "Convention") != "MF" or _required(rules, "TermConvention") != "MF" or _required(rules, "Rule") != "Backward" or _required(rules, "EndOfMonth") != "false":
                    raise ExposureFraPricingError(f"{trade_id} schedule convention changed")
                start_date = _qd(_raw_date(_required(rules, "StartDate")))
                end_date = _qd(_raw_date(_required(rules, "EndDate")))
                tenor = ql.Period(_required(rules, "Tenor"))
                schedule = ql.Schedule(start_date, end_date, tenor, calendar,
                                       ql.ModifiedFollowing, ql.ModifiedFollowing,
                                       ql.DateGeneration.Backward, False)
                notional = float(_required(leg, "./Notionals/Notional"))
                payer_text = _required(leg, "Payer").lower()
                if payer_text not in {"true", "false"}:
                    raise ExposureFraPricingError("leg payer flag must be true or false")
                payer = payer_text == "true"
                for period in range(len(schedule) - 1):
                    accrual_start, accrual_end = schedule[period], schedule[period + 1]
                    payment = calendar.adjust(accrual_end, ql.ModifiedFollowing)
                    if payment <= _qd(market.asof):
                        continue
                    fixing_date = None
                    projected_rate = None
                    if kind == "Fixed":
                        if _required(leg, "DayCounter") != "30/360":
                            raise ExposureFraPricingError("fixed day counter changed")
                        rate = float(_required(leg, "./FixedLegData/Rates/Rate"))
                        accrual = ql.Thirty360(ql.Thirty360.USA).yearFraction(accrual_start, accrual_end)
                    elif kind == "Floating":
                        floating = leg.find("FloatingLegData")
                        if (floating is None or _required(leg, "DayCounter") != "A360"
                                or _required(floating, "Index") != "USD-FedFunds"
                                or _required(floating, "IsAveraged").lower() != "true"
                                or _required(floating, "FixingDays") != "2"):
                            raise ExposureFraPricingError("averaged overnight convention changed")
                        spread = float(_required(floating, "./Spreads/Spread"))
                        index_calendar = fedfunds.fixingCalendar()
                        values = ql.Schedule(accrual_start, accrual_end,
                                             ql.Period(1, ql.Days), index_calendar,
                                             ql.Following, ql.Following,
                                             ql.DateGeneration.Backward, False)
                        first_fixing = index_calendar.advance(values[0], -2, ql.Days, ql.Preceding)
                        if first_fixing < _qd(market.asof):
                            raise ExposureFraPricingError("averaged overnight coupon requires historical fixing")
                        # QuantExt AverageONIndexedCouponPricer defaults to its
                        # Takada approximation: projected accumulation is the
                        # log ratio of endpoint discount factors, not the sum
                        # of individually forecast overnight coupons.
                        projected_discounts = [usd_projection.discount(values[i])
                                               for i in range(len(values))]
                        accumulated = log_discount_growth(projected_discounts)
                        independent = 0.0
                        for daily in range(len(values) - 1):
                            value_start, value_end = values[daily], values[daily + 1]
                            independent += log_discount_growth((
                                usd_projection.discount(value_start),
                                usd_projection.discount(value_end)))
                        residuals.append(abs(accumulated - independent))
                        accrual = ql.Actual360().yearFraction(accrual_start, accrual_end)
                        rate = simple_rate_from_log_growth(accumulated, accrual, spread=spread)
                        fixing_date = _pd(first_fixing)
                        projected_rate = rate
                    else:
                        raise ExposureFraPricingError(f"unsupported original leg type {kind!r}")
                    amount = signed_coupon_amount(notional, accrual, rate, payer)
                    df = usd_discount.discount(payment)
                    rows.append(ExposureFraCashflow(trade_id, leg_number, _pd(payment),
                        _pd(accrual_start), _pd(accrual_end), "USD", amount, df,
                        usd_to_eur, discounted_cashflow_value(amount, df, usd_to_eur),
                        fixing_date, projected_rate))
        npvs = {trade.get("id"): sum(row.present_value_eur for row in rows if row.trade_id == trade.get("id"))
                for trade in trades}
        if abs(npvs["averageOIS"] - npvs["averageOIS1"] - npvs["averageOIS2"]) > 1e-7:
            raise ExposureFraPricingError("combined overnight swap does not reconcile its separate legs")
        unfulfilled = (
            f"curves: {len(market.curve_report_blockers)} source report dependencies remain, including calibration output",
            "simulation: simulation.xml 81,3M grid, 1000 SobolBrownianBridge paths and five-currency calibrated cross-asset model remain unbuilt",
            "xva: netting.xml CPTY_A inactive CSA, Default/USD/CPTY_A_SR_USD, cube.csv.gz, scenariodata.csv.gz and requested CVA aggregation remain unbuilt",
            "reports: original ordinary NPV and cashflow schemas are not emitted by this diagnostic",
        )
        return ExposureFraPricingDiagnostic(market, tuple(rows), npvs,
                                            max(residuals, default=0.0), unfulfilled,
                                            simulation_market=sampled_market)
    finally:
        ql.Settings.instance().evaluationDate = old_date


__all__ = ["ExposureFraCashflow", "ExposureFraPricingDiagnostic", "ExposureFraPricingError",
           "price_original_exposure_fra"]


def main(argv: list[str] | None = None) -> int:
    """Emit a pricing-only JSON diagnostic; never write requested ORE reports."""
    import argparse
    import json
    from dataclasses import asdict

    parser = argparse.ArgumentParser(description="Price unchanged Exposure FRA portfolio only")
    parser.add_argument("ore_xml", type=Path)
    args = parser.parse_args(argv)
    result = price_original_exposure_fra(args.ore_xml)
    print(json.dumps({
        "scope": result.scope,
        "entrypoint": str(result.market.entrypoint),
        "source_sha256": dict(result.market.source_sha256),
        "npv_eur": dict(result.npv_eur),
        "cashflows": [asdict(row) for row in result.cashflows],
        "max_independent_rate_residual": result.max_independent_rate_residual,
        "unfulfilled_analytics": result.unfulfilled_analytics,
    }, default=lambda value: value.isoformat() if isinstance(value, date) else value,
       indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
