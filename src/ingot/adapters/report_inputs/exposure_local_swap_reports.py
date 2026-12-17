"""Independent today's-market rows for same-currency swaps in mixed exposure."""
from __future__ import annotations

from dataclasses import dataclass
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_exercise_conventions import validate_standard_index_conventions
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.product_inputs.ore_term_swaps import OreTermSwapPortfolio
from ingot.conventions.daycounts import year_fraction
from ingot.errors import UnsupportedInputError
from ingot.reports.additional_result_schema import NativeAdditionalResult, NativeAdditionalResultSet
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import OreNpvReportRow
from ingot.scenario_pricing.lgm_swap_paths import _coupon_period


@dataclass(frozen=True, slots=True)
class LocalSwapReports:
    npv: tuple[OreNpvReportRow, ...] = ()
    cashflows: tuple[OreCashflowReportRow, ...] = ()
    additional_results: tuple[NativeAdditionalResultSet, ...] = ()


def _ordinary_engine(assembly):
    engine = ET.fromstring(assembly.source_files["pricingEnginesFile"].read_bytes())
    nodes = engine.findall("./Product[@type='Swap']")
    if len(nodes) != 1:
        raise UnsupportedInputError("same-currency swap needs one source pricing engine")
    model, engine_name = nodes[0].findtext("Model"), nodes[0].findtext("Engine")
    if ((model, engine_name) != ("DiscountedCashflows", "DiscountingSwapEngine")
            or any(len(node) for path in ("ModelParameters", "EngineParameters")
                   for node in nodes[0].findall(path))):
        raise UnsupportedInputError("same-currency swap source engine is outside the represented contract")
    return model, engine_name


def _additional(trade, flows, source_flows, *, model, engine):
    """Native Swap::additionalData and setLegBasedAdditionalData, from rows."""
    data = {
        "startDate": min(f.accrual_start for f in source_flows).isoformat(),
        "isdaAssetClass": "Interest Rate", "isdaBaseProduct": "IR Swap",
        "isdaSubProduct": "Fixed Float", "isdaTransaction": "",
        "PricingConfigModel": model,
        "PricingConfigEngine": engine,
    }
    fixed_bps, floating_npv = None, None
    for i, leg in enumerate(trade.legs):
        label = str(i+1)
        items = [f for f in flows if f.leg_no == i]
        if not items:
            raise UnsupportedInputError("same-currency swap has no future coupon for leg metadata")
        first = min(items, key=lambda f: f.accrual_end)
        sign = -1. if leg.payer else 1.
        pv = sum(f.present_value for f in items)
        data.update({
            f"legType[{label}]": "Fixed" if leg.leg_type == "fixed" else "Floating",
            f"isPayer[{label}]": leg.payer, f"notionalCurrency[{label}]": leg.currency,
            f"legNPV[{label}]": pv, f"originalNotional[{label}]": leg.notional,
            f"amount[{label}]": first.amount*sign,
            f"paymentDate[{label}]": first.payment_date.isoformat(),
            f"currentNotional[{label}]": first.notional, f"rate[{label}]": first.coupon,
        })
        if leg.leg_type == "fixed":
            fixed_bps = sign*sum(f.notional*f.accrual*f.discount_factor for f in items)*1e-4
            data[f"PV01[{label}]"] = abs(fixed_bps)
        else:
            floating_npv = pv
            data[f"index[{label}]"] = trade_index_name(leg)
            data[f"spread[{label}]"] = leg.spread
    if fixed_bps:
        data["atmForward"] = -floating_npv / fixed_bps / 1e4
    fields = {
        key: NativeAdditionalResult("bool" if isinstance(value, bool) else
            "string" if isinstance(value, str) else "double", value)
        for key, value in data.items()}
    # ORE SwapEngineBuilderBase registers both names; the report exposes its
    # vector of supported product types rather than a single trade label.
    fields["PricingConfigProductType"] = NativeAdditionalResult(
        "vector_string", ("CapFloor_as_Swap", "Swap"))
    return NativeAdditionalResultSet(trade.trade_id, fields, {})


def trade_index_name(leg):
    from ingot.conventions.indices import make_index
    return make_index(leg.index, tenor=leg.tenor).name()


def price_local_exposure_swaps(assembly, portfolio: OreTermSwapPortfolio | None) -> LocalSwapReports:
    """Use the selected pricing role, never the simulated time-zero curve."""
    if portfolio is None:
        return LocalSwapReports()
    assembly.assert_sources_unchanged()
    model, engine = _ordinary_engine(assembly)
    validate_standard_index_conventions(assembly, lane="ordinary term swap lane")
    if (portfolio.conventions_sha256 != assembly.source_sha256["conventionsFile"]
            or any(value != assembly.source_sha256.get(key) for key, value in portfolio.source_sha256)):
        raise UnsupportedInputError("same-currency swap book changed source identity")
    history = load_exposure_fixings(assembly)
    role = assembly.roles["pricing"]
    asof, base = assembly.asof, assembly.report_request.base_currency
    rows, npv, additional = [], [], []
    for trade in portfolio.trades:
        source_flows = [f for f in portfolio.cashflows if f.trade_id == trade.trade_id]
        flows = []
        for f in source_flows:
            if f.pay_date <= asof:
                continue
            curve = role.discount_curves[f.currency]
            fixing = None
            if f.index is not None:
                key = (f.index, f.fixing_date)
                if f.fixing_date < asof:
                    fixing = history[key]
                elif f.fixing_date == asof and key in history:
                    # ORE loads an explicit as-of observation when
                    # implyTodaysFixings is false (or the CSVLoader cutoff
                    # admits it). If it is not selected, today's coupon is
                    # projected as usual.
                    fixing = history[key]
                else:
                    projection = role.index_curves[f.index]
                    period = _coupon_period(portfolio.ibor_indices[f.index], f,
                        portfolio.fixing_days_by_leg[f.trade_id, f.leg_no])
                    fixing = (projection.discount(ql.Date.from_date(period.value_date)) /
                              projection.discount(ql.Date.from_date(period.maturity_date))-1.) / period.accrual
            rate = f.fixed_rate if fixing is None else fixing + f.spread
            sign = -1. if f.payer else 1.
            amount = sign*f.notional*f.accrual*rate
            accrued = (sign*f.notional*rate*year_fraction(f.coupon_day_count, f.accrual_start,
                            min(asof, f.accrual_end)) if asof > f.accrual_start else 0.)
            df = float(curve.discount(ql.Date.from_date(f.pay_date)))
            fx = role.local_to(f.currency, base)
            pv = amount*df
            flows.append(OreCashflowReportRow(f.trade_id, "Swap", f.cashflow_no, f.leg_no,
                f.pay_date, "InterestProjected" if fixing is not None and f.fixing_date > asof else "Interest",
                amount, f.currency, rate, f.accrual, f.accrual_start, f.accrual_end, accrued,
                f.fixing_date, fixing, f.notional, df, pv, fx, pv*fx, base))
        first = trade.legs[0]
        maturity = max(f.pay_date for f in source_flows)
        pv = sum(row.present_value for row in flows)
        fx = role.local_to(first.currency, base)
        npv.append(OreNpvReportRow(trade.trade_id, "Swap", maturity, _maturity_time(asof,maturity),
            pv, first.currency, pv*fx, base, first.notional, first.currency, first.notional*fx,
            trade.netting_set, trade.counterparty))
        additional.append(_additional(trade, flows, source_flows, model=model, engine=engine))
        rows.extend(flows)
    assembly.assert_sources_unchanged()
    return LocalSwapReports(tuple(npv), tuple(rows), tuple(additional))
