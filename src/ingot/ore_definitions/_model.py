"""Internal simulation XML reader helpers."""
from __future__ import annotations

from math import isfinite
import re
import xml.etree.ElementTree as ET
from ingot.ore_definitions.types import CorrelationSpec, CrossAssetModel, LgmModelSpec, LgmParameterSpec, ModelResolution
from ingot.ore_definitions._xml_common import SimulationXmlError, _children, _one, _text, _check_children, _check_attributes, _parse_bool, _parse_list_text, _parse_float_list, parse_period
from ingot.ore_definitions._parameters import _parse_discretization


_CURRENCY_RE = re.compile(r"[A-Z]{3}\Z")

_MODEL_FIELDS = {
    "Discretization", "SalvagingAlgorithm", "IntegrationPolicy",
    "PiecewiseIntegration", "DomesticCcy", "Currencies", "Equities",
    "InflationIndices", "CreditNames", "Commodities", "BootstrapTolerance",
    "Measure", "InterestRateModels", "ForeignExchangeModels", "EquityModels",
    "InflationIndexModels", "CreditModels", "CommodityModels",
    "CreditStates", "InstantaneousCorrelations",
}

def _parse_parameter_spec(node: ET.Element, *, calibration_type: str,
                          kind: str) -> LgmParameterSpec:
    if kind == "volatility":
        allowed = {"Calibrate", "VolatilityType", "ParamType", "TimeGrid", "InitialValue"}
        type_field = "VolatilityType"
    else:
        allowed = {"Calibrate", "ReversionType", "ParamType", "TimeGrid", "InitialValue"}
        type_field = "ReversionType"
    _check_children(node, allowed, repeatable=frozenset({"TimeGrid", "InitialValue"}))
    calibrate = _parse_bool(
        _text(node, "Calibrate", required=True), f"{node.tag}/Calibrate",
    )
    model_type = _text(node, type_field, required=True)
    if model_type.casefold() not in {"hagan", "hullwhite"}:
        raise SimulationXmlError(f"unsupported {node.tag}/{type_field} {model_type!r}")
    raw_parameter_type = _text(node, "ParamType", required=True)
    if raw_parameter_type.casefold() not in {"constant", "piecewise"}:
        raise SimulationXmlError(f"unsupported {node.tag}/ParamType {raw_parameter_type!r}")
    parameter_type = "Constant" if raw_parameter_type.casefold() == "constant" else "Piecewise"
    times = _parse_float_list(node, "TimeGrid")
    values = _parse_float_list(node, "InitialValue", required=True)
    if any(time <= 0 for time in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise SimulationXmlError(f"{node.tag}/TimeGrid must be strictly increasing and positive")
    if kind == "volatility" and any(value < 0 for value in values):
        raise SimulationXmlError("LGM volatility InitialValue entries must be non-negative")
    if parameter_type == "Constant" and (times or len(values) != 1):
        raise SimulationXmlError(f"constant {node.tag} needs one value and no time grid")
    bootstrap_start = calibrate and calibration_type.casefold() == "bootstrap"
    if parameter_type == "Piecewise" and not bootstrap_start and len(values) != len(times) + 1:
        raise SimulationXmlError(
            f"piecewise {node.tag} needs one more InitialValue than TimeGrid entries"
        )
    values_role = "calibration_starting_values" if calibrate else "fixed"
    return LgmParameterSpec(parameter_type, times, values, calibrate, values_role)


def _currency(value: str, label: str) -> str:
    result = value.strip().upper()
    if not _CURRENCY_RE.fullmatch(result):
        raise SimulationXmlError(f"{label} must be a three-letter currency code, got {value!r}")
    return result


def _parse_lgm(node: ET.Element) -> LgmModelSpec:
    allowed = {
        "Qualifier", "Currency", "CalibrationType", "Volatility", "Reversion",
        "ParameterTransformation", "FloatSpreadMapping", "OptionExpiries",
        "OptionTerms", "OptionStrikes",
    }
    _check_children(node, allowed)
    _check_attributes(node, {"qualifier", "currency"})
    qualifier_node = _one(node, "Qualifier")
    currency_node = _one(node, "Currency")
    if qualifier_node is not None and currency_node is not None:
        raise SimulationXmlError("LGM cannot contain both Qualifier and Currency")
    qualifier_attr = node.attrib.get("qualifier") or node.attrib.get("currency")
    qualifier_child = (
        qualifier_node.text if qualifier_node is not None else
        currency_node.text if currency_node is not None else None
    )
    if qualifier_attr and qualifier_child and qualifier_attr.strip() != qualifier_child.strip():
        raise SimulationXmlError("LGM currency qualifier attribute conflicts with its child")
    qualifier = (qualifier_attr or qualifier_child or "default").strip()
    if qualifier.casefold() != "default":
        qualifier = _currency(qualifier, "LGM Qualifier")

    calibration_type = _text(node, "CalibrationType", required=True)
    normalized = calibration_type.casefold()
    calibration_types = {
        "bootstrap": "Bootstrap",
        "bestfit": "BestFit",
        "firstbestfitthenbootstrap": "FirstBestFitThenBootstrap",
        "statisticalwithriskneutralvolatility": "StatisticalWithRiskNeutralVolatility",
        "none": "None",
    }
    try:
        calibration_type = calibration_types[normalized]
    except KeyError as exc:
        raise SimulationXmlError(f"unknown LGM CalibrationType {calibration_type!r}") from exc

    vol_node = _one(node, "Volatility", required=True)
    rev_node = _one(node, "Reversion", required=True)
    volatility = _parse_parameter_spec(
        vol_node, calibration_type=calibration_type, kind="volatility",
    )
    reversion = _parse_parameter_spec(
        rev_node, calibration_type=calibration_type, kind="reversion",
    )
    vol_type = _text(vol_node, "VolatilityType", required=True)
    rev_type = _text(rev_node, "ReversionType", required=True)

    transform = _one(node, "ParameterTransformation")
    if transform is not None:
        _check_children(transform, {"ShiftHorizon", "Scaling"})
        shift_raw = _text(transform, "ShiftHorizon", required=True)
        scale_raw = _text(transform, "Scaling", required=True)
        try:
            shift_horizon, scaling = float(shift_raw), float(scale_raw)
        except (TypeError, ValueError) as exc:
            raise SimulationXmlError("LGM ShiftHorizon and Scaling must be numeric") from exc
    else:
        shift_horizon, scaling = 0.0, 1.0
    if not isfinite(shift_horizon) or shift_horizon < 0:
        raise SimulationXmlError("LGM ShiftHorizon must be finite and non-negative")
    if not isfinite(scaling) or scaling <= 0:
        raise SimulationXmlError("LGM Scaling must be finite and positive")
    spread_mapping = _text(node, "FloatSpreadMapping") or "proRata"
    if spread_mapping.casefold() not in {"nextcoupon", "prorata", "simple"}:
        raise SimulationXmlError(f"unknown LGM FloatSpreadMapping {spread_mapping!r}")
    return LgmModelSpec(
        qualifier=qualifier,
        calibration_type=calibration_type,
        volatility_type=vol_type,
        reversion_type=rev_type,
        volatility=volatility,
        reversion=reversion,
        shift_horizon=shift_horizon,
        scaling=scaling,
        float_spread_mapping=spread_mapping,
        calibration_expiries=_parse_list_text(node, "OptionExpiries"),
        calibration_terms=_parse_list_text(node, "OptionTerms"),
        calibration_strikes=_parse_list_text(node, "OptionStrikes"),
    )


def _parse_factor(value: str, label: str) -> str:
    result = value.strip()
    if ":" not in result:
        raise SimulationXmlError(f"{label} must use TYPE:NAME form")
    factor_type, name = result.split(":", 1)
    if factor_type.upper() not in {"IR", "FX", "EQ", "INF", "CR", "COM"} or not name.strip():
        raise SimulationXmlError(f"unknown correlation factor {value!r}")
    return f"{factor_type.upper()}:{name.strip().upper()}"


def _parse_correlations(node: ET.Element | None) -> tuple[CorrelationSpec, ...]:
    if node is None:
        return ()
    _check_children(node, {"Correlation"}, repeatable=frozenset({"Correlation"}))
    result: list[CorrelationSpec] = []
    seen: set[tuple[tuple[str, int | None], tuple[str, int | None]]] = set()
    for item in _children(node, "Correlation"):
        _check_attributes(item, {"factor1", "factor2", "index1", "index2"})
        factor1 = _parse_factor(item.attrib.get("factor1", ""), "Correlation/@factor1")
        factor2 = _parse_factor(item.attrib.get("factor2", ""), "Correlation/@factor2")
        try:
            index1 = int(item.attrib["index1"]) if "index1" in item.attrib else None
            index2 = int(item.attrib["index2"]) if "index2" in item.attrib else None
            value = float((item.text or "").strip())
        except ValueError as exc:
            raise SimulationXmlError("correlation indices and value must be numeric") from exc
        if (index1 is not None and index1 < 0) or (index2 is not None and index2 < 0):
            raise SimulationXmlError("correlation factor indices must be non-negative")
        if not isfinite(value) or value < -1.0 or value > 1.0:
            raise SimulationXmlError("correlation value must be finite and between -1 and 1")
        key = tuple(sorted(((factor1, index1), (factor2, index2))))
        if key[0] == key[1]:
            raise SimulationXmlError("a factor cannot be correlated with itself")
        if key in seen:
            raise SimulationXmlError("duplicate instantaneous correlation pair")
        seen.add(key)
        result.append(CorrelationSpec(factor1, factor2, value, index1, index2))
    return tuple(result)


def _parse_cross_asset_model(node: ET.Element, legacy_discretization: str | None,
                             warnings: list[str]) -> CrossAssetModel:
    _check_children(node, _MODEL_FIELDS)
    domestic = _currency(_text(node, "DomesticCcy", required=True), "DomesticCcy")
    currencies_node = _one(node, "Currencies", required=True)
    _check_children(currencies_node, {"Currency"}, repeatable=frozenset({"Currency"}))
    currencies = tuple(
        _currency((item.text or "").strip(), "CrossAssetModel/Currencies/Currency")
        for item in _children(currencies_node, "Currency")
    )
    if not currencies or len(set(currencies)) != len(currencies):
        raise SimulationXmlError("CrossAssetModel/Currencies must be non-empty and unique")
    if domestic not in currencies:
        raise SimulationXmlError("DomesticCcy must appear in CrossAssetModel/Currencies")

    tolerance_raw = _text(node, "BootstrapTolerance", required=True)
    try:
        tolerance = float(tolerance_raw)
    except (TypeError, ValueError) as exc:
        raise SimulationXmlError("BootstrapTolerance must be numeric") from exc
    if not isfinite(tolerance) or tolerance <= 0:
        raise SimulationXmlError("BootstrapTolerance must be finite and positive")

    raw_measure = _text(node, "Measure") or ""
    if raw_measure and raw_measure.casefold() not in {"lgm", "ba"}:
        raise SimulationXmlError(f"unknown CrossAssetModel Measure {raw_measure!r}")
    measure = (
        "LGM" if raw_measure.casefold() == "lgm" else
        "BA" if raw_measure.casefold() == "ba" else ""
    )
    raw_discretization = _text(node, "Discretization")
    if raw_discretization is not None:
        discretization = _parse_discretization(raw_discretization)
        if legacy_discretization is not None:
            warnings.append(
                "Parameters/Discretization is deprecated when CrossAssetModel/Discretization is present; "
                "the CrossAssetModel value is effective."
            )
    elif legacy_discretization is not None:
        discretization = legacy_discretization
        warnings.append("Parameters/Discretization is deprecated; use CrossAssetModel/Discretization.")
    else:
        discretization = "Exact"

    lgm_models: list[LgmModelSpec] = []
    unsupported: list[str] = []
    unsupported_data: list[XmlElementRecord] = []
    ir_node = _one(node, "InterestRateModels")
    if ir_node is not None:
        _check_children(ir_node, {"LGM", "HWModel"}, repeatable=frozenset({"LGM", "HWModel"}))
        if _children(ir_node, "LGM") and _children(ir_node, "HWModel"):
            raise SimulationXmlError("InterestRateModels cannot mix LGM and HWModel definitions")
        lgm_models.extend(_parse_lgm(child) for child in _children(ir_node, "LGM"))
        if _children(ir_node, "HWModel"):
            unsupported.append("InterestRateModels/HWModel")
            unsupported_data.extend(_record_element(child) for child in _children(ir_node, "HWModel"))

    # These are valid ORE model sections, but this reader only types IR LGM.
    for section in (
        "ForeignExchangeModels", "EquityModels", "InflationIndexModels",
        "CreditModels", "CommodityModels", "CreditStates",
    ):
        if _one(node, section) is not None:
            unsupported.append(section)
            unsupported_data.append(_record_element(_one(node, section)))

    # Retain non-IR asset coordinates and mark them as unsupported by this
    # LGM-focused reader even when their matching model section is absent.
    for section in ("Equities", "InflationIndices", "CreditNames", "Commodities"):
        coordinate_node = _one(node, section)
        if coordinate_node is not None and _children(coordinate_node):
            unsupported.append(section)
            unsupported_data.append(_record_element(coordinate_node))

    by_qualifier: dict[str, LgmModelSpec] = {}
    for model_spec in lgm_models:
        key = "default" if model_spec.qualifier.casefold() == "default" else model_spec.qualifier
        if key in by_qualifier:
            raise SimulationXmlError(f"duplicate LGM model qualifier {key!r}")
        by_qualifier[key] = model_spec
    resolutions: dict[str, ModelResolution] = {}
    if lgm_models:
        for currency in currencies:
            model_spec = by_qualifier.get(currency)
            source_qualifier = currency
            if model_spec is None:
                model_spec = by_qualifier.get("default")
                source_qualifier = "default"
            if model_spec is None:
                raise SimulationXmlError(
                    f"no currency-specific or default LGM model is configured for {currency}"
                )
            resolutions[currency] = ModelResolution(
                currency, model_spec, source_qualifier,
            )

    correlations = _parse_correlations(_one(node, "InstantaneousCorrelations"))
    piecewise_raw = _text(node, "PiecewiseIntegration")
    piecewise = (
        _parse_bool(piecewise_raw, "CrossAssetModel/PiecewiseIntegration")
        if piecewise_raw else True
    )
    return CrossAssetModel(
        domestic_currency=domestic,
        currencies=currencies,
        measure=measure,
        discretization=discretization,
        bootstrap_tolerance=tolerance,
        interest_rate_models=tuple(lgm_models),
        resolved_interest_rate_models=resolutions,
        correlations=correlations,
        unsupported_model_sections=tuple(unsupported),
        unsupported_model_data=tuple(unsupported_data),
        salvaging_algorithm=_text(node, "SalvagingAlgorithm") or "None",
        integration_policy=_text(node, "IntegrationPolicy") or "",
        piecewise_integration=piecewise,
    )
