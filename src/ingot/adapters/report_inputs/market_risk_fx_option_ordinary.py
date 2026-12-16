"""Ordinary live FX option rows from selected ORE pricing sources."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.risk_inputs.market_risk_fx_volatility import _selected_vol_source
from ingot.sensitivity.types import UnsupportedSensitivityError
from ingot.adapters.ore_exposure_requirements import portfolio_market_requirements
from ingot.adapters.ore_exposure_selected_market import build_selected_exposure_market
from ingot.adapters.ore_exposure_source import (
    resolve_common_source_files, resolve_currency_configuration_path,
)
from ingot.adapters.ore_fixing_selection import fixing_controls_from_setup, select_fixing_source
from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.report_inputs.exposure_fx_source import _source_fx_options
from ingot.adapters.report_inputs.exposure_ordinary_rows import ExposureOrdinaryRows
from ingot.errors import UnsupportedInputError
from ingot.market.fx import fx_spot_conversion_factor
from ingot.market.ql_conventions import fx_value_date
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_npv import OreNpvReportRow


@dataclass(frozen=True, slots=True)
class OrdinaryFxOptionReceipt:
    rows: ExposureOrdinaryRows
    source_sha256: tuple[tuple[str, str], ...]


def _verify_engine(raw: bytes) -> None:
    root = ET.fromstring(raw)
    options = root.findall("./Product[@type='FxOption']")
    if root.tag != "PricingEngines" or len(options) != 1:
        raise UnsupportedInputError("one configured FX option pricing engine is required")
    option = options[0]
    if (option.attrib != {"type": "FxOption"}
            or sorted(node.tag for node in option)
            != ["Engine", "EngineParameters", "Model", "ModelParameters"]
            or any(node.attrib for node in option)
            or option.findtext("Model", "").strip() != "GarmanKohlhagen"
            or option.findtext("Engine", "").strip() != "AnalyticEuropeanEngine"
            or any(len(node) for node in option if node.tag != "EngineParameters")
            or any((option.findtext(tag) or "").strip() for tag in ("ModelParameters", "EngineParameters"))):
        raise UnsupportedInputError("FX option requires GarmanKohlhagen/AnalyticEuropeanEngine")
    params = tuple(option.find("EngineParameters"))
    if (len(params) > 1 or any(p.tag != "Parameter" or p.attrib != {"name": "SensitivityTemplate"}
                               or len(p) or not (p.text or "").strip() for p in params)):
        raise UnsupportedInputError("unsupported FX option engine parameters")


def _fx_rows(terms, asof, base, curves, spots, volatility, conventions_file):
    bought, sold = terms.bought_currency, terms.sold_currency
    pair = (bought, sold)
    if terms.expiry <= asof:
        raise UnsupportedInputError("expired FX option ordinary output has not been validated")
    if pair not in spots:
        raise UnsupportedInputError("FX option requires direct source-oriented spot and volatility")
    foreign, domestic = curves[bought], curves[sold]
    if any(curve.referenceDate().to_date() != asof for curve in (foreign, domestic)):
        raise UnsupportedInputError("FX option pricing curve date differs from source as-of")
    convention = resolve_fx_spot_convention(conventions_file, pair)
    ref = ql.Date.from_date(fx_value_date(asof, convention) if convention.spot_days else asof)
    delivery = ql.Date.from_date(fx_value_date(terms.expiry, convention) if convention.spot_days else terms.expiry)
    expiry = ql.Date.from_date(terms.expiry)
    spot = spots[pair]
    forward = spot * domestic.discount(ref) / foreign.discount(ref) * foreign.discount(delivery) / domestic.discount(delivery)
    variance = volatility.blackVariance(expiry, terms.strike, True)
    if not isfinite(variance) or variance < 0 or not isfinite(forward) or forward <= 0:
        raise UnsupportedInputError("invalid configured FX option variance")
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if terms.option_type == "Call" else ql.Option.Put, terms.strike)
    discount = domestic.discount(expiry)
    signed_notional = terms.position * terms.bought_amount
    unit_price = ql.BlackCalculator(payoff, forward, sqrt(variance), discount).value()
    expected = unit_price / discount * signed_notional

    def flow_row(currency, payment, amount, df, kind):
        fx = fx_spot_conversion_factor(spots, currency, base)
        pv = amount * df
        return OreCashflowReportRow(terms.trade_id, "FxOption", 1, 0, payment, kind,
            amount, currency, None, None, None, None, None, None, None, None,
            df, pv, fx, pv * fx, base)

    fx = fx_spot_conversion_factor(spots, sold, base)
    flows = [flow_row(sold, terms.expiry, expected, discount, "ExpectedFlow")]
    npv_local = unit_price * signed_notional
    if terms.premium_amount and terms.premium_pay_date > asof:
        currency, payment = terms.premium_currency, terms.premium_pay_date
        premium = flow_row(currency, payment, -terms.position * terms.premium_amount,
                           curves[currency].discount(ql.Date.from_date(payment)), "Premium")
        flows.append(premium)
        npv_local += premium.present_value * fx_spot_conversion_factor(spots, currency, sold)
    maturity = terms.maturity
    maturity_time = ql.ActualActual(ql.ActualActual.ISDA).yearFraction(
        ql.Date.from_date(asof), ql.Date.from_date(maturity))
    row = OreNpvReportRow(terms.trade_id, "FxOption", maturity, maturity_time,
        npv_local, sold, npv_local * fx, base, terms.sold_amount, sold,
        terms.sold_amount * fx, terms.netting_set, terms.counterparty)
    return row, tuple(flows)


def price_ordinary_fx_option_partition(source: Path, trade_id: str) -> OrdinaryFxOptionReceipt:
    """Price one explicit source option, with no dependence on neighbours or a sensitivity role."""
    source = Path(source).resolve()
    raw = source.read_bytes()
    root = ET.fromstring(raw)
    asof, _, paths = resolve_common_source_files(source, root)
    hashes = {key: sha256(value.read_bytes()).hexdigest() for key, value in paths.items()}
    if ("calendarAdjustment" in paths
            or resolve_currency_configuration_path(source, root) is not None):
        raise UnsupportedInputError("ordinary FX option has unverified calendar/currency overrides")
    _verify_engine(paths["pricingEnginesFile"].read_bytes())
    request = read_request(source, analytic_scope=frozenset({"npv"}), trade_ids=(),
                           allow_empty_portfolio=True, allow_external_pricing_engines=True)
    terms, portfolio_digest = _source_fx_options(request, trade_ids=(trade_id,))
    if portfolio_digest != hashes["portfolioFile"]:
        raise UnsupportedInputError("FX option source portfolio changed")
    trade = terms[0]
    base = request.context.base_currency
    if base not in (trade.bought_currency, trade.sold_currency):
        raise UnsupportedInputError("FX option third-currency reporting closure has not been validated")
    requirements = portfolio_market_requirements(paths["portfolioFile"], base, trade_ids=(trade_id,))
    pricing = resolve_market_roles(root, paths["marketConfigFile"]).get("pricing")
    if (pricing is None or pricing.requested_configuration != request.market_configuration
            or request.context.asof != asof):
        raise UnsupportedInputError("FX option pricing role differs from the selected source request")
    imply_today, cutoff = fixing_controls_from_setup(root.find("./Setup"))
    fixing_selection = select_fixing_source(paths["fixingDataFile"], asof=asof,
                                           imply_today=imply_today, cutoff=cutoff)
    state = build_selected_exposure_market(
        paths, asof, {"pricing": pricing}, requirements, (), fixing_selection=fixing_selection)
    discount = pricing.objects["DiscountingCurves"].values
    try:
        curves = {ccy: state.curves[discount[ccy]] for ccy in requirements.currencies}
    except KeyError as exc:
        raise UnsupportedInputError(f"missing selected FX option discount curve: {exc}") from exc
    pair = trade.bought_currency + trade.sold_currency
    try:
        vol, _, _, _ = _selected_vol_source(
            source, request, pair, ordinary_atm=True)
    except UnsupportedSensitivityError as exc:
        raise UnsupportedInputError(str(exc)) from exc
    spot_ref = pricing.objects["FxSpots"].values.get(pair)
    spot = state.spots.get(spot_ref)
    if spot is None or spot.pair != pair:
        raise UnsupportedInputError("selected FX option spot differs from configured source")
    row, flows = _fx_rows(trade, asof, base, curves,
        {(trade.bought_currency, trade.sold_currency): spot.value}, vol, paths["conventionsFile"])
    if source.read_bytes() != raw or any(sha256(paths[key].read_bytes()).hexdigest() != digest
                                         for key, digest in hashes.items()):
        raise UnsupportedInputError("selected FX option sources changed during ordinary valuation")
    hashes["oreXml"] = sha256(raw).hexdigest()
    return OrdinaryFxOptionReceipt(ExposureOrdinaryRows((row,), flows), tuple(sorted(hashes.items())))
