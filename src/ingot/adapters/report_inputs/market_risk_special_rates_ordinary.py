"""Ordinary source-priced advance OIS and term versus weekly BMA reports."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import fsum
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.ore_helper_fixings import fixing_policy_request
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_exposure_requirements import portfolio_market_requirements, selected_pair_key
from ingot.adapters.ore_exposure_selected_market import build_selected_exposure_market
from ingot.adapters.ore_fixing_selection import applicable_fixings_for_index
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_fixings import read_selected_fixings
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.ore_run_validation import validate_pricing_engines
from ingot.adapters.ore_trade_input import _parse_leg
from ingot.adapters.risk_inputs.market_risk_basis_swaps import _geared_leg
from ingot.adapters.risk_inputs.market_risk_ordinary_ois import price_plain_floating_coupons
from ingot.cashflows.bma import bma_coupon_last_fixing
from ingot.cashflows.schedules import _calendar, _convention
from ingot.conventions.daycounts import day_counter
from ingot.conventions.indices import make_index, resolve_index
from ingot.domain import SwapLeg
from ingot.errors import UnsupportedInputError
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market_builders.future_helper import _exact_history
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.market_types import BuiltMarket
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import OreNpvReportRow


class OrdinarySpecialRateError(UnsupportedInputError):
    """The selected contract or market is outside this ordinary rates slice."""


@dataclass(frozen=True, slots=True)
class OrdinarySpecialRateReports:
    npv_rows: tuple[OreNpvReportRow, ...]
    cashflow_rows: tuple[OreCashflowReportRow, ...]
    excluded: tuple[tuple[str, str], ...]
    source_sha256: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class _Terms:
    trade_id: str
    counterparty: str
    netting_set: str
    legs: tuple[tuple[SwapLeg, float, bool], ...]
    bma_leg: int | None


def _bma_name() -> str:
    return f"{ql.BMAIndex().currency().code()}-SIFMA"


def ordinary_special_rate_family(trade: ET.Element) -> str | None:
    """Structural dispatcher, not a statement that the full terms are supported."""
    if trade.findtext("TradeType") != "Swap":
        return None
    legs = trade.findall("./SwapData/LegData")
    if any(leg.findtext("./FloatingLegData/Index") == _bma_name() for leg in legs):
        return "weekly BMA"
    if len(legs) == 1:
        index = legs[0].findtext("./FloatingLegData/Index")
        if index:
            try:
                if resolve_index(index).overnight:
                    return "advance OIS"
            except ValueError:
                pass
    return None


def _terms(trade: ET.Element, family: str, asof: date) -> _Terms:
    data = trade.find("./SwapData")
    raw_legs = data.findall("./LegData")
    env = trade.find("./Envelope")
    counterparty = (env.findtext("./CounterParty") or "").strip() if env is not None else ""
    netting_set = (env.findtext("./NettingSetId") or "").strip() if env is not None else ""
    if (data.attrib or len(data) != len(raw_legs)
            or sorted(child.tag for child in trade) != ["Envelope", "SwapData", "TradeType"]
            or len(env.findall("./CounterParty")) != 1 or len(env.findall("./NettingSetId")) != 1
            or not counterparty or not netting_set):
        raise OrdinarySpecialRateError("requires a plain SwapData and explicit envelope")
    legs = []
    bma = []
    for number, raw in enumerate(raw_legs):
        if raw.attrib or raw.findtext("LegType") != "Floating":
            raise OrdinarySpecialRateError("requires only plain floating legs")
        if raw.findtext("./FloatingLegData/Index") == _bma_name():
            if any(raw.find(f"./FloatingLegData/{field}") is not None for field in
                   ("FixingDays", "IsInArrears", "IsAveraged", "HasSubPeriods", "IncludeSpread")):
                raise OrdinarySpecialRateError("custom weekly BMA reset controls are unsupported")
            leg = _parse_leg(raw)
            if leg.spread != 0 or leg.payment_convention not in {"F", "Following"}:
                raise OrdinarySpecialRateError("weekly BMA requires zero spread and Following payment")
            bma.append(number)
            legs.append((leg, 1., False))
        else:
            leg, gearing, arrears = _geared_leg(raw)
            # QuantExt OvernightLeg routes close-enough-zero gearing to FixedRateCoupon.
            # 1e-16 is not close enough under QuantLib's zero-specific comparison.
            if ql.close_enough(gearing, 0.0):
                raise OrdinarySpecialRateError("zero-equivalent gearing has a different native fixed-coupon report contract")
            legs.append((leg, gearing, arrears))

    if any(leg.start < asof for leg, _, _ in legs):
        raise OrdinarySpecialRateError("accrued or past coupon reporting is outside this source slice")
    if family == "advance OIS":
        leg, _, arrears = legs[0]
        if (len(legs) != 1 or bma or not resolve_index(leg.index).overnight
                or arrears or not leg.fixing_days_explicit or leg.fixing_days != 0):
            raise OrdinarySpecialRateError("requires one advance-compounded overnight leg with explicit zero fixing lag")
        bma_number = None
    else:
        if len(legs) != 2 or len(bma) != 1:
            raise OrdinarySpecialRateError("requires one term leg and one weekly BMA leg")
        bma_number = bma[0]
        term, _, _ = legs[1 - bma_number]
        muni, _, _ = legs[bma_number]
        if (resolve_index(term.index).overnight or term.payer == muni.payer
                or (term.currency, term.notional, term.start, term.end) !=
                   (muni.currency, muni.notional, muni.start, muni.end)
                or muni.currency != ql.BMAIndex().currency().code()):
            raise OrdinarySpecialRateError("weekly BMA requires opposite term and BMA legs on common dates, currency and notional")
    return _Terms(trade.get("id"), counterparty, netting_set, tuple(legs), bma_number)


def _row(terms, leg, leg_no, number, pay, start, end, fixing, fixing_value,
         rate, accrual, amount, market, fx):
    asof = market.asof
    if start < asof or pay <= asof:
        raise OrdinarySpecialRateError("accrued or past coupon reporting is outside this source slice")
    discount = market.discount_curves[leg.currency].discount(ql.Date.from_date(pay))
    pv = amount * discount
    return OreCashflowReportRow(
        terms.trade_id, "Swap", number, leg_no, pay,
        "InterestProjected" if fixing > asof else "Interest",
        amount, leg.currency, rate, accrual, start, end, 0., fixing,
        fixing_value, leg.notional, discount, pv, fx, pv * fx, market.base_currency,
    )


def _bma_cashflows(terms, market, selection, leg_no, fx):
    """Extract the actual weekly average coupons, not a quarterly forward proxy."""
    leg, _, _ = terms.legs[leg_no]
    term, fraction, _ = terms.legs[1 - leg_no]
    calendar = _calendar(leg.calendar)
    schedule = ql.Schedule(
        ql.Date.from_date(leg.start), ql.Date.from_date(leg.end), ql.Period(leg.tenor), calendar,
        _convention(leg.convention), _convention(leg.term_convention),
        ql.DateGeneration.Forward, leg.end_of_month,
    )
    dates = tuple(schedule)
    if len(dates) < 2:
        raise OrdinarySpecialRateError("weekly BMA schedule is empty")
    scheduled = tuple((left, right, calendar.adjust(right, ql.Following))
                      for left, right in zip(dates, dates[1:]))
    index = ql.BMAIndex(ql.YieldTermStructureHandle(market.forwarding_curves[leg.index]))
    ibor = make_index(
        term.index, forwarding_curve=market.forwarding_curves[term.index],
        override=market.index_overrides.get(term.index))
    # The Python bindings expose AverageBMALeg only through BMASwap. The
    # term leg here is not priced; the ordinary term coupon kernel deals with it.
    swap = ql.BMASwap(ql.BMASwap.Payer, leg.notional, schedule, fraction, term.spread,
                      ibor, day_counter(term.day_count), schedule, index, day_counter(leg.day_count))
    rows = []
    history = {ql.Date.from_date(day): value
               for day, value in applicable_fixings_for_index(selection, leg.index).items()}
    with _exact_history(index, history):
        coupons = tuple(swap.bmaLeg())
        if len(coupons) != len(scheduled):
            raise OrdinarySpecialRateError("weekly BMA coupon count differs from source schedule")
        for number, (cashflow, (start, end, pay)) in enumerate(zip(coupons, scheduled), 1):
            coupon = ql.as_floating_rate_coupon(cashflow)
            if coupon is None or (coupon.date(), coupon.accrualStartDate(), coupon.accrualEndDate()
                                  ) != (pay, start, end):
                raise OrdinarySpecialRateError("weekly BMA payment or accrual geometry differs from source")
            rate = float(coupon.rate())
            # Unit gearing and zero spread were checked above. The native
            # fixing-value report cell is the actual weighted weekly rate.
            rows.append(_row(
                terms, leg, leg_no, number, pay.to_date(), start.to_date(), end.to_date(),
                bma_coupon_last_fixing(index, start, end), rate, rate,
                float(coupon.accrualPeriod()), (-1 if leg.payer else 1) * float(coupon.amount()),
                market, fx,
            ))
    return tuple(rows)


def _value(terms, market, request, selection):
    rows = []
    currency = terms.legs[0][0].currency
    fx = fx_spot_conversion_factor(market.fx_spots_asof, currency, market.base_currency)
    for number, (leg, gearing, arrears) in enumerate(terms.legs):
        if number == terms.bma_leg:
            rows.extend(_bma_cashflows(terms, market, selection, number, fx))
            continue
        flows = price_plain_floating_coupons(
            terms.trade_id, number, leg, gearing, arrears, market, request.use_at_par_coupons_trades)
        for priced in flows:
            flow = priced.flow
            # Source cashflowutils.cpp reports the inferred index fixing of
            # an overnight coupon from its already geared, rounded binary rate.
            # Keep that display cancellation out of the economic valuation.
            report_fixing = ((flow.coupon - leg.spread) / gearing
                             if terms.bma_leg is None else flow.fixing_value)
            rows.append(_row(
                terms, leg, number, flow.cashflow_no, flow.pay_date, flow.accrual_start,
                flow.accrual_end, flow.fixing_date, report_fixing, flow.coupon,
                flow.accrual, priced.amount, market, fx))
    if not rows:
        raise OrdinarySpecialRateError("no future floating coupon rows")
    npv = fsum(row.present_value for row in rows)
    maturity = max(row.payment_date for row in rows)
    notional = terms.legs[0][0].notional
    return OreNpvReportRow(
        terms.trade_id, "Swap", maturity, _maturity_time(market.asof, maturity),
        npv, currency, npv * fx, market.base_currency, notional, currency,
        notional * fx, terms.netting_set, terms.counterparty,
    ), tuple(rows)


def _market(request, requirements, selection):
    role = resolve_pricing_configuration(request.market_config_file, request.market_configuration)
    asof = request.context.asof
    selected = build_selected_exposure_market(
        request.source_files, asof, {"pricing": role}, requirements, (), fixing_selection=selection,
    )
    role_maps = role.objects
    discounts, forwards, spots, overrides, blockers = {}, {}, {}, {}, {}
    source_request = fixing_policy_request(
        selection, curve_config_file=request.curve_config_file,
        conventions_file=request.conventions_file, fixing_data_file=request.fixing_data_file)
    for names, section, bank in (
        (requirements.currencies, "DiscountingCurves", discounts),
        (requirements.indexes, "IndexForwardingCurves", forwards),
    ):
        for name in sorted(names):
            ref = role_maps[section].values.get(name)
            curve = selected.curves.get(ref)
            if curve is None:
                blockers[name] = selected.blockers.get(
                    ref, f"selected pricing {section} mapping is absent for {name!r}")
                continue
            if section == "IndexForwardingCurves":
                if name == _bma_name():
                    config = ET.parse(request.curve_config_file).getroot()
                    node = next(c for c in config.findall("./YieldCurves/YieldCurve")
                                if c.findtext("./CurveId") == ref.rsplit("/", 1)[-1])
                    segments = node.findall("./Segments/*")
                    if (len(segments) != 1 or segments[0].tag != "Simple"
                            or segments[0].findtext("./Type") != "BMA Basis Swap"):
                        blockers[name] = "pricing BMA index does not select a represented BMA basis curve"
                        continue
                else:
                    identifier = ref.rsplit("/", 1)[-1]
                    try:
                        spec = resolve_curve_specs(source_request, {identifier})[identifier]
                    except (ValueError, RuntimeError, KeyError) as exc:
                        blockers[name] = f"selected pricing index conventions are unsupported: {exc}"
                        continue
                    overrides.update(spec.index_overrides)
            bank[name] = curve
    mapping = role_maps["FxSpots"].values
    for pair in sorted(requirements.pairs):
        key = selected_pair_key(mapping, pair)
        spot = selected.spots.get(mapping.get(key))
        if spot is not None:
            spots[(key[:3], key[3:])] = spot.value
    market = BuiltMarket(asof, request.context.base_currency, discounts, forwards, spots,
                         selection.fixings, {}, overrides)
    return market, blockers


def price_market_risk_special_rates(ore_xml: Path, *, trade_ids: tuple[str, ...]) -> OrdinarySpecialRateReports:
    """Price explicit ordinary subsets; never infer inclusion from a trade name."""
    path = Path(ore_xml).resolve()
    request = read_request(path, analytic_scope=frozenset({"npv"}), trade_ids=(),
                           allow_empty_portfolio=True, allow_external_pricing_engines=True)
    source_paths = {"oreXml": path, **request.source_files}
    before = {key: sha256(value.read_bytes()).hexdigest() for key, value in source_paths.items()}
    root = ET.parse(path).getroot()
    setup = root.find("./Setup")
    if (not request.use_at_par_coupons_curves or request.imply_todays_fixings
            or any(setup.findtext(f"./Parameter[@name='{name}']")
                   for name in ("calendarAdjustment", "currencyConfiguration"))):
        raise OrdinarySpecialRateError("unsupported ordinary special-rates market or fixing controls")
    validate_pricing_engines(setup, request.input_dir, {"Swap"})
    portfolio = request.source_files["portfolioFile"]
    raw_nodes = {trade.get("id"): trade for trade in ET.parse(portfolio).getroot().findall("./Trade")}
    if not trade_ids or not set(trade_ids) <= raw_nodes.keys() or len(set(trade_ids)) != len(trade_ids):
        raise OrdinarySpecialRateError("ordinary special-rates trade selection must be explicit and unique")
    npvs, flows, excluded, terms = [], [], [], []
    for trade_id in trade_ids:
        node = raw_nodes[trade_id]
        family = ordinary_special_rate_family(node)
        if family is None:
            excluded.append((trade_id, "ordinary rates special-case family is unsupported"))
            continue
        try:
            terms.append(_terms(node, family, request.context.asof))
        except (ValueError, RuntimeError) as exc:
            excluded.append((trade_id, str(exc)))
    if terms:
        selection = read_selected_fixings(request)
        requirements = portfolio_market_requirements(
            portfolio, request.context.base_currency, trade_ids=tuple(t.trade_id for t in terms))
        with source_curve_ql_state(request.context.asof, at_par_coupons=request.use_at_par_coupons_curves):
            market, blockers = _market(request, requirements, selection)
        with source_curve_ql_state(request.context.asof, at_par_coupons=request.use_at_par_coupons_trades):
            for term in terms:
                try:
                    for leg, _, _ in term.legs:
                        for key in (leg.currency, leg.index):
                            if key in blockers:
                                raise OrdinarySpecialRateError(blockers[key])
                    npv, coupons = _value(term, market, request, selection)
                except (ValueError, RuntimeError, KeyError) as exc:
                    excluded.append((term.trade_id, str(exc)))
                else:
                    npvs.append(npv)
                    flows.extend(coupons)
    if {key: sha256(value.read_bytes()).hexdigest() for key, value in source_paths.items()} != before:
        raise OrdinarySpecialRateError("ordinary special-rates pricing source changed")
    return OrdinarySpecialRateReports(tuple(npvs), tuple(flows), tuple(excluded), tuple(sorted(before.items())))
