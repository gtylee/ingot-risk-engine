"""Guard the native EQ/commodity source declarations omitted by IR/FX marginal pricing.

This checks the bounded input grammar needed to attest native market demand.
It does not calibrate these models or use them in the financial route.
"""
from __future__ import annotations

from math import isfinite

import QuantLib as ql

from ingot.adapters.ore_equity_source_xml import optional_text, source_boolean, unique_node


def _required(node, field):
    value = optional_text(node, field)
    if not value:
        raise ValueError(f"{node.tag}: missing native marginal calibration field {field}")
    return value


def _finite(text, label):
    if "_" in text or not text.isascii():
        raise ValueError(f"{label}: invalid native calibration number")
    value = float(text)
    if not isfinite(value):
        raise ValueError(f"{label}: nonfinite native calibration value")
    return value


def _grid(node, *, equity, calibrate):
    kind = _required(node, "ParamType")
    if kind not in {"Constant", "Piecewise"}:
        raise ValueError(f"{node.tag}: unsupported native marginal ParamType {kind!r}")
    time = unique_node(node, "TimeGrid")
    if time is None:
        raise ValueError(f"{node.tag}: required native calibration TimeGrid is absent")
    time_text = optional_text(node, "TimeGrid")
    times = tuple(_finite(x.strip(), node.tag) for x in time_text.split(",")) if time_text else ()
    seeds = tuple(_finite(x.strip(), node.tag) for x in _required(node, "InitialValue").split(","))
    if any(t <= 0 for t in times) or any(x >= y for x, y in zip(times, times[1:])):
        raise ValueError(f"{node.tag}: invalid native ordered calibration TimeGrid")
    if ((kind == "Constant" and (times or len(seeds) != 1))
            or kind == "Piecewise" and not calibrate and len(seeds) != len(times) + int(equity)
            or equity and any(v <= 0 for v in seeds)):
        raise ValueError(f"{node.tag}: invalid native marginal parameter grid")


def _options(template, *, required, equity):
    options = unique_node(template, "CalibrationOptions")
    if options is None:
        if required or equity:
            raise ValueError(f"{template.tag}: native CalibrationOptions are required")
        return
    expiries = optional_text(options, "Expiries")
    strikes = optional_text(options, "Strikes")
    exp = tuple(x.strip() for x in expiries.split(",")) if expiries else ()
    k = tuple(x.strip() for x in strikes.split(",")) if strikes else ()
    if unique_node(options, "Expiries") is None or (required and not exp) or (k and len(k) != len(exp)):
        raise ValueError(f"{template.tag}: missing or inconsistent native calibration option axes")
    if any(ql.Period(tenor).length() <= 0 for tenor in exp):
        raise ValueError(f"{template.tag}: unrepresented native marginal calibration expiry")
    if any(value != "ATMF" and _finite(value, template.tag) <= 0 for value in k):
        raise ValueError(f"{template.tag}: invalid strike for native marginal calibration")


def validate_trailing_model_scope(model, *, equity_currencies, commodity_currencies) -> None:
    """Check native source terms even though IR/FX pricing does not build these models."""
    _dormant_credit_scope(model)
    ccys = {(node.text or "").strip() for node in model.findall("Currencies/Currency")}
    for configs, tag, bindings in (
        ("EquityModels", "CrossAssetLGM", equity_currencies),
        ("CommodityModels", "CommoditySchwartz", commodity_currencies),
    ):
        parents = unique_node(model, configs)
        templates = {}
        for template in () if parents is None else parents:
            key = template.get("name", "")
            if template.tag != tag or template.attrib.keys() != {"name"} or not key or key in templates:
                raise ValueError(f"{configs}: unrepresented or duplicate native marginal template")
            templates[key] = _required(template, "Currency")
            calibration_type = _required(template, "CalibrationType")
            if calibration_type not in {"None", "Bootstrap", "BestFit"}:
                raise ValueError(f"{configs}/{key}: unsupported native CalibrationType {calibration_type!r}")
            equity = tag == "CrossAssetLGM"
            sigma = unique_node(template, "Sigma")
            if sigma is None:
                raise ValueError(f"{configs}/{key}: native Sigma is required")
            calibrate = source_boolean(_required(sigma, "Calibrate"), "marginal Sigma/Calibrate")
            if equity:
                _grid(sigma, equity=True, calibrate=calibrate)
            else:
                kappa, season = (unique_node(template, name) for name in ("Kappa", "Seasonality"))
                if kappa is None or season is None:
                    raise ValueError("native commodity calibration needs explicit Kappa and Seasonality")
                for field in (sigma, kappa):
                    if _finite(_required(field, "InitialValue"), field.tag) < 0:
                        raise ValueError(f"{field.tag}: negative native commodity model seed")
                calibrate_kappa = source_boolean(_required(kappa, "Calibrate"), "marginal Kappa/Calibrate")
                calibrate_season = source_boolean(optional_text(season, "Calibrate", default="false"),
                                                   "marginal Seasonality/Calibrate")
                _grid(season, equity=False, calibrate=calibrate_season)
                calibrate |= calibrate_kappa or calibrate_season
                source_boolean(optional_text(template, "DriftFreeState", default="false"), "DriftFreeState")
            _options(template, required=calibrate, equity=equity)
        for name, currency in bindings.items():
            bound = templates.get(name, templates.get("default"))
            if bound != currency or currency not in ccys:
                raise ValueError(f"{configs}/{name}: model and measured market currency must share an active IR factor")


def _dormant_credit_scope(model):
    # Native parses dormant credit templates before any analytics, although
    # this branch cannot consume a credit model or credit option surface.
    configs = unique_node(model, "CreditModels")
    seen = set()
    for template in () if configs is None else configs:
        name = template.get("name", "")
        if (template.tag != "LGM" or template.attrib.keys() != {"name"} or not name or name in seen
                or _required(template, "CalibrationType") != "None"):
            raise ValueError("unrepresented dormant native credit calibration template")
        seen.add(name)
        for group, quote_type in (("Volatility", "VolatilityType"), ("Reversion", "ReversionType")):
            item = unique_node(template, group)
            if (item is None or _required(item, quote_type) not in {"HullWhite", "Hagan"}
                    or _required(item, "ParamType") not in {"Constant", "Piecewise"}
                    or source_boolean(_required(item, "Calibrate"), f"dormant credit {group}")):
                raise ValueError("unrepresented dormant native credit calibration settings")
            if unique_node(item, "TimeGrid") is None:
                raise ValueError("native dormant credit calibration requires a TimeGrid declaration")
            for field in ("TimeGrid", "InitialValue"):
                text = optional_text(item, field)
                for value in text.split(",") if text else ():
                    _finite(value.strip(), f"dormant credit {field}")
        options = unique_node(template, "CalibrationCdsOptions")
        if options is not None:
            lists = [tuple(raw.split(",")) if (raw := optional_text(options, key)) else ()
                     for key in ("Expiries", "Terms", "Strikes")]
            if len(lists[0]) != len(lists[1]) or lists[2] and len(lists[2]) != len(lists[0]):
                raise ValueError("invalid native dormant credit calibration option axes")
        transform = unique_node(template, "ParameterTransformation")
        if transform is not None:
            for field in ("ShiftHorizon", "Scaling"):
                _finite(_required(transform, field), field)
        spread = optional_text(template, "FloatSpreadMapping", default="proRata")
        if spread.casefold() not in {"nextcoupon", "prorata", "simple"}:
            raise ValueError("unrepresented dormant native credit float spread method")
