"""Selected spread-strike Black index CDS option source and exact coupon-strike slice."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from math import fsum, sqrt
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_curve_closure import _build_curve_closure
from ingot.adapters.report_inputs.curvebuilding_credit_common import read_credit_quotes
from ingot.adapters.risk_inputs.market_risk_credit_vol_inventory import _named_market_value
from ingot.adapters.risk_inputs.ore_credit_risk_source import (
    _bool, _date, _fields, _params, _required, _source_contract, build_source_hazard,
)
from ingot.errors import UnsupportedInputError
from ingot.products.cds import midpoint_cds_components


def _selected_flat_spread_vol(source, index, exercise):
    market = ET.parse(source.paths["marketConfigFile"]).getroot()
    ref = _named_market_value(market, source.role.selected_configuration, "CDSVolatilities",
                              "CDSVolatility", "name", index)
    prefix, _, key = (ref or "").partition("/")
    if prefix != "CDSVolatility" or not key:
        raise UnsupportedInputError("missing selected credit spread volatility curve")
    config = ET.parse(source.paths["curveConfigFile"]).getroot()
    matches = [n for n in config.findall("./CDSVolatilities/CDSVolatility")
               if n.findtext("CurveId") == key]
    if len(matches) != 1:
        raise UnsupportedInputError("missing or duplicate selected credit volatility curve")
    curve = matches[0]
    _fields(curve, {"CurveId", "CurveDescription", "Expiries", "QuoteName"})
    expiries = [x.strip() for x in _required(curve, "Expiries").split(",")]
    name = (curve.findtext("QuoteName") or key).strip()
    anchor = ql.Date.from_date(source.asof)
    ends = [anchor + ql.Period(e) for e in expiries]
    if not ends or ends != sorted(set(ends)) or not anchor < exercise <= ends[-1]:
        raise UnsupportedInputError("unsupported or out-of-strip credit option expiry")
    quote_ids = {f"INDEX_CDS_OPTION/RATE_LNVOL/{name}/{e}" for e in expiries}
    vols = set(read_credit_quotes(source.paths["marketDataFile"].read_bytes(), quote_ids,
                                  source.asof).values())
    if len(vols) != 1 or min(vols) <= 0.0:
        raise UnsupportedInputError("non-flat or non-positive source lognormal spread volatility")
    return vols.pop()


def ordinary_black_index_option(source, trade, engines, roles, discount, pricing_reference, credits):
    """Price the live, cash-settled, no-realised-default coupon-strike case.

    Strike-annuity adjustment is zero when strike equals the running coupon.
    Other strikes require native reconciliation of the implied-hazard annuity;
    they are not silently repriced with this shortcut.
    """
    kind = "IndexCreditDefaultSwapOption"
    opts = engines.findall(f"./Product[@type='{kind}']")
    mid = engines.findall("./Product[@type='IndexCreditDefaultSwap']")
    if (len(opts) != 1 or len(mid) != 1 or opts[0].findtext("Model") != "Black"
            or opts[0].findtext("Engine") != "BlackIndexCdsOptionEngine"
            or opts[0].findall("ModelParameters/*") or mid[0].findall("ModelParameters/*")):
        raise UnsupportedInputError("requires source Black index option with midpoint basket underlying")
    params = _params(opts[0].find("EngineParameters"))
    if (set(params) - {"Curve", "FepCurve", "SensitivityTemplate"}
            or any(params.get(k, "Underlying") != "Underlying" for k in ("Curve", "FepCurve"))):
        raise UnsupportedInputError("requires uncalibrated constituent curves for underlying and FEP")
    data = trade.find(f"./{kind}Data")
    _fields(data, {"Strike", "StrikeType", "OptionData", "IndexCreditDefaultSwapData"})
    if (data.findtext("StrikeType") or "Spread").strip() != "Spread":
        raise UnsupportedInputError("only spread strikes are supported")
    option = data.find("OptionData")
    _fields(option, {"LongShort", "OptionType", "Style", "Settlement", "PayOffAtExpiry", "ExerciseDates"})
    _fields(option.find("ExerciseDates"), {"ExerciseDate"})
    if (_required(option, "Style") != "European" or _required(option, "Settlement") != "Cash"
            or _bool(_required(option, "PayOffAtExpiry"))):
        raise UnsupportedInputError("requires European cash settlement without payoff-at-expiry override")
    position = _required(option, "LongShort")
    if position not in {"Long", "Short"}:
        raise UnsupportedInputError("invalid CDS option direction")
    expiry = _date(_required(option, "ExerciseDates/ExerciseDate"))
    if expiry <= source.asof:
        raise UnsupportedInputError("expired option handling is outside the ordinary pricing slice")
    u = deepcopy(data.find("IndexCreditDefaultSwapData"))
    if u is None:
        raise UnsupportedInputError("missing index CDS option underlying")
    index = _required(u, "CreditCurveId")
    # Tenor-decorated market names, realised defaults, dates and initial upfront
    # are outside this verified basket branch. The strict shared parser checks
    # there are no prior/defaulted notional or recovery/auction constituent fields.
    synthetic = ET.Element("Trade", attrib={"id": trade.get("id", "")})
    ET.SubElement(synthetic, "TradeType").text = "IndexCreditDefaultSwap"
    synthetic.append(u)
    terms, _ = _source_contract(synthetic, mid[0])
    strike = float(_required(data, "Strike"))
    if (terms.currency != source.base_currency or len(terms.components) < 2
            or not terms.start > expiry or not terms.end > terms.start
            or terms.protection_start != expiry + timedelta(days=1)
            or terms.trade_date is not None or terms.upfront_date is not None
            or terms.upfront_rate not in {0.0, None} or not terms.rebates_accrual
            or strike <= 0 or strike != terms.running_rate):
        raise UnsupportedInputError("requires forward-starting positive coupon-strike live domestic basket with no upfront")
    if _required(option, "OptionType") != ("Call" if terms.buyer else "Put"):
        raise UnsupportedInputError("source option side differs from underlying protection direction")
    if trade.findall("./Envelope/AdditionalFields/*"):
        raise UnsupportedInputError("option envelope overrides are unsupported")
    qexpiry = ql.Date.from_date(expiry)
    anchor = ql.Date.from_date(source.asof)
    vol = _selected_flat_spread_vol(source, index, qexpiry)
    # For cash settlement ORE prices the underlying using the in-currency
    # calibration role. Collateral and in-currency exercise DFs need not match.
    inccy = roles.get("irCalibration") or roles.get("lgmcalibration")
    if inccy is None:
        raise UnsupportedInputError("missing in-currency calibration market role")
    key = inccy.objects["DiscountingCurves"].values.get(source.base_currency)
    if not key:
        raise UnsupportedInputError("missing in-currency CDS option discount handle")
    if key == pricing_reference:
        underlying_discount = discount
    else:
        curves, failures, _, _ = _build_curve_closure((key,), source.paths, source.asof, {}, {})
        if failures or key not in curves:
            raise UnsupportedInputError(f"unavailable in-currency CDS option discount curve: {failures}")
        underlying_discount = curves[key]
    for name, _ in terms.components:
        if name not in credits:
            credits[name] = build_source_hazard(source, name)
    components = {name: credits[name] for name, _ in terms.components}
    result = midpoint_cds_components(
        replace(terms, trade_date=expiry, upfront_rate=None), asof=source.asof,
        discount=underlying_discount, credit=components)
    notional = fsum(n for _, n in terms.components)
    annuity = abs(result.clean_coupon_leg) / (notional * terms.running_rate)
    if annuity <= 0.0:
        raise UnsupportedInputError("non-positive source Black risky annuity")
    forward = abs(result.protection_leg) * terms.running_rate / abs(result.clean_coupon_leg)
    dc = ql.Actual365Fixed()
    trade_df = discount.discount(qexpiry)
    inccy_df = underlying_discount.discount(qexpiry)
    discounted_fep = trade_df * fsum(
        n * (1.0 - components[name][1]) * components[name][0].defaultProbability(qexpiry)
        for name,n in terms.components)
    adj_forward = forward + discounted_fep * inccy_df / (trade_df * annuity * notional)
    unit = ql.blackFormula(ql.Option.Call if terms.buyer else ql.Option.Put,
                           strike, adj_forward, vol * sqrt(dc.yearFraction(anchor, qexpiry)))
    npv = (1.0 if position == "Long" else -1.0) * trade_df / inccy_df * annuity * notional * unit
    return terms, npv, result.premiums
