"""Private source binding and staging for native parStressConversion.

This module is deliberately not connected to the CLI or report publisher. It
binds an unmodified ORE source set, evaluates one absolute aliased rates stress
with the existing private par inverter, and returns an in-memory result.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

from ingot.adapters.ore_xml import _param, _resolve
from ingot.adapters.risk_inputs.ore_par_stress_inverse_private import (
    PrivateParStressInversion, invert_private_absolute_par_shifts,
)
from ingot.adapters.risk_inputs.ore_zero_to_par_private import SpreadedParCurveRole
from ingot.adapters.risk_inputs.ore_zero_to_par_private import evaluate_private_spreaded_par_quotes
from ingot.errors import UnsupportedInputError
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.ore_definitions.sensitivity import RiskDefinitionError, parse_sensitivity_xml
from ingot.ore_definitions.stress import StressCase, parse_stress_xml
from ingot.risk_factors import RiskFactorKey
from ingot.sensitivity.par_instruments import RateParInstrument


@dataclass(frozen=True, slots=True)
class PrivateParStressConversionRequest:
    """Immutable source-bound request for one conversion-only stress case."""

    scenario_label: str
    discount_qualifier: str
    index_qualifier: str
    discount_curve_reference: str
    index_curve_reference: str
    helper_keys: tuple[RiskFactorKey, ...]
    index_helper_keys: tuple[RiskFactorKey, ...]
    target_par_shifts: Mapping[RiskFactorKey, float]
    output_filename: str
    source_paths: Mapping[str, Path]
    source_sha256: Mapping[str, str]
    market_source_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        if (not self.scenario_label or not self.discount_qualifier or not self.index_qualifier
                or not self.discount_curve_reference or not self.index_curve_reference
                or not self.helper_keys or len(self.helper_keys) != len(set(self.helper_keys))
                or len(self.index_helper_keys) != len(self.helper_keys)
                or len(self.index_helper_keys) != len(set(self.index_helper_keys))
                or set(self.helper_keys) & set(self.index_helper_keys)
                or not self.output_filename):
            raise ValueError("private par-stress conversion identity is incomplete")
        shifts = dict(self.target_par_shifts)
        if set(shifts) != set((*self.helper_keys, *self.index_helper_keys)) or any(
                isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value)
                for value in shifts.values()):
            raise ValueError("private par-stress conversion targets are invalid")
        paths, digests, market = (dict(self.source_paths), dict(self.source_sha256),
                                  dict(self.market_source_sha256))
        if not paths or set(paths) != set(digests) or not market:
            raise ValueError("private par-stress source manifest is incomplete")
        for digest in (*digests.values(), *market.values()):
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError("private par-stress source manifest has an invalid digest")
        object.__setattr__(self, "target_par_shifts", MappingProxyType(shifts))
        object.__setattr__(self, "source_paths", MappingProxyType(paths))
        object.__setattr__(self, "source_sha256", MappingProxyType(digests))
        object.__setattr__(self, "market_source_sha256", MappingProxyType(market))

    def verify_source_files(self) -> None:
        for name, path in self.source_paths.items():
            if not path.is_file() or sha256(path.read_bytes()).hexdigest() != self.source_sha256[name]:
                raise UnsupportedInputError(f"par-stress source changed after binding: {name}")


@dataclass(frozen=True, slots=True)
class PrivateParStressConversionStage:
    """Computed conversion result; it has no write or publication operation."""

    scenario_label: str
    output_filename: str
    zero_shifts: Mapping[RiskFactorKey, float]
    recomputed_par_quotes: Mapping[RiskFactorKey, float]
    target_par_quotes: Mapping[RiskFactorKey, float]
    helper_pillar_dates: Mapping[RiskFactorKey, date]
    source_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        keys = set(self.zero_shifts)
        if (not self.scenario_label or not self.output_filename or not keys
                or set(self.recomputed_par_quotes) != keys or set(self.target_par_quotes) != keys
                or set(self.helper_pillar_dates) != keys):
            raise ValueError("private par-stress conversion stage has inconsistent axes")
        for name in ("zero_shifts", "recomputed_par_quotes", "target_par_quotes",
                     "helper_pillar_dates", "source_sha256"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def _analytic_parameters(node: ET.Element) -> dict[str, str]:
    result: dict[str, str] = {}
    for child in node:
        if child.tag != "Parameter" or set(child.attrib) != {"name"}:
            raise UnsupportedInputError("parStressConversion has an unsupported parameter node")
        name, value = child.get("name", "").strip(), (child.text or "").strip()
        if not name or not value or name in result:
            raise UnsupportedInputError("parStressConversion has an empty or duplicate parameter")
        result[name] = value
    allowed = {"active", "marketConfigFile", "stressConfigFile", "sensitivityConfigFile",
               "pricingEnginesFile", "stressZeroScenarioDataFile", "scenarioOutputFile",
               "outputThreshold", "lowerBound", "upperBound", "accuracy"}
    required = {"marketConfigFile", "stressConfigFile", "sensitivityConfigFile",
                "pricingEnginesFile", "stressZeroScenarioDataFile"}
    if set(result) - allowed or not required <= set(result):
        raise UnsupportedInputError("parStressConversion has unsupported or missing source parameters")
    return result


def _parse_conversion_stress(path: Path):
    """Accept only native empty non-rate placeholder sections around the case."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedInputError(f"parStressConversion stress XML is invalid: {exc}") from exc
    if root.tag != "StressTesting":
        raise UnsupportedInputError("parStressConversion stress source has the wrong root")
    for case in root.findall("./StressTest"):
        for child in tuple(case):
            if child.tag not in {"SecuritySpreads", "RecoveryRates", "SurvivalProbabilities"}:
                continue
            if child.attrib or list(child) or (child.text or "").strip():
                raise UnsupportedInputError("parStressConversion contains a populated unsupported family")
            case.remove(child)
    try:
        return parse_stress_xml(ET.tostring(root, encoding="unicode"))
    except RiskDefinitionError as exc:
        raise UnsupportedInputError(f"parStressConversion stress source is invalid: {exc}") from exc


def _source_paths(ore_file: Path, setup: ET.Element, params: Mapping[str, str]) -> dict[str, Path]:
    root = ore_file.parent.parent if ore_file.parent.name.casefold() == "input" else ore_file.parent
    input_path = _resolve(root, _param(setup, "inputPath", "Input"))
    paths = {"ore": ore_file}
    setup_names = ("marketDataFile", "fixingDataFile", "curveConfigFile", "conventionsFile",
                   "portfolioFile", "pricingEnginesFile")
    for name in setup_names:
        value = _param(setup, name)
        if value:
            paths[f"setup:{name}"] = _resolve(input_path, value)
    for name in ("marketConfigFile", "stressConfigFile", "sensitivityConfigFile", "pricingEnginesFile"):
        paths[f"analytic:{name}"] = _resolve(input_path, params[name])
    missing = next((f"{name}={path}" for name, path in paths.items() if not path.is_file()), None)
    if missing:
        raise UnsupportedInputError(f"parStressConversion source file is absent: {missing}")
    return paths


def bind_private_par_stress_conversion_request(
    ore_file: Path, market: MarketSnapshot,
) -> PrivateParStressConversionRequest:
    """Bind one conversion-only, absolute, aliased rates stress from source XML."""
    if not isinstance(market, MarketSnapshot):
        raise TypeError("parStressConversion binding requires a selected MarketSnapshot")
    ore_file = Path(ore_file).resolve()
    try:
        root = ET.parse(ore_file).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedInputError(f"cannot read parStressConversion entrypoint: {exc}") from exc
    if root.tag != "ORE":
        raise UnsupportedInputError("parStressConversion entrypoint must have an ORE root")
    setup, analytics = root.find("./Setup"), root.find("./Analytics")
    if setup is None or analytics is None:
        raise UnsupportedInputError("parStressConversion entrypoint lacks Setup or Analytics")
    selected = [node for node in analytics.findall("./Analytic")
                if node.get("type") == "parStressConversion"]
    if len(selected) != 1 or _param(selected[0], "active", "N").upper() != "Y":
        raise UnsupportedInputError("entrypoint must select exactly one active parStressConversion")
    if any(node is not selected[0] and _param(node, "active", "N").upper() == "Y"
           for node in analytics.findall("./Analytic")):
        raise UnsupportedInputError("private parStressConversion cannot piggyback another active analytic")
    params = _analytic_parameters(selected[0])
    markets = root.find("./Markets")
    requested_market = _param(markets, "simulation", "default") if markets is not None else "default"
    if market.selected_market_role is None or market.selected_market_role.selected_configuration != "default":
        raise UnsupportedInputError("parStressConversion needs the source-selected default market role")
    if market.selected_market_role.selected_configuration != requested_market:
        raise UnsupportedInputError("selected market snapshot differs from the ORE simulation role")
    paths = _source_paths(ore_file, setup, params)
    try:
        sensitivity = parse_sensitivity_xml(paths["analytic:sensitivityConfigFile"])
        stress = _parse_conversion_stress(paths["analytic:stressConfigFile"])
    except (OSError, RiskDefinitionError) as exc:
        raise UnsupportedInputError(f"parStressConversion source definitions are invalid: {exc}") from exc
    if not stress.use_spreaded_term_structures or not sensitivity.use_spreaded_term_structures:
        raise UnsupportedInputError("private parStressConversion requires spreaded source curves")
    if len(stress.cases) != 1:
        raise UnsupportedInputError("private parStressConversion requires exactly one source stress case")
    case: StressCase = stress.cases[0]
    if not case.par_ir_curves or case.par_cap_floor_volatilities or case.par_survival_probability:
        raise UnsupportedInputError("private conversion requires only the native IR par-stress flag")

    definitions = tuple(sensitivity.shifts)
    discounts = tuple(item for item in definitions if item.family == "DiscountCurves")
    indices = tuple(item for item in definitions if item.family == "IndexCurves")
    if (len(definitions) != 2 or len(discounts) != 1 or len(indices) != 1
            or not discounts[0].par_conversion_xml or discounts[0].par_conversion_xml != indices[0].par_conversion_xml):
        raise UnsupportedInputError("private conversion requires one discount/index pair with shared par helpers")
    discount, index = discounts[0], indices[0]
    if discount.shift_type != "Absolute" or index.shift_type != "Absolute":
        raise UnsupportedInputError("private conversion accepts absolute par targets only")
    if discount.tenors != index.tenors or not discount.tenors:
        raise UnsupportedInputError("discount/index helper axes must have the same explicit tenor grid")
    if market.currency_discount_curves.get(discount.qualifier.upper()) != market.index_forward_curves.get(index.qualifier):
        raise UnsupportedInputError("discount/index source curves are not the same selected alias")
    discount_id = market.currency_discount_curves[discount.qualifier.upper()]
    index_id = market.index_forward_curves[index.qualifier]
    if discount_id != index_id or discount_id not in market.curve_specs:
        raise UnsupportedInputError("selected discount/index curve identity is unavailable or conflicting")
    if market.curve_specs[discount_id].currency.upper() != discount.qualifier.upper():
        raise UnsupportedInputError("discount axis currency differs from its selected source curve")
    role = market.selected_market_role
    dmap = role.objects.get("DiscountingCurves")
    imap = role.objects.get("IndexForwardingCurves")
    dref = dmap.values.get(discount.qualifier) if dmap else None
    iref = imap.values.get(index.qualifier) if imap else None
    expected_ref = f"Yield/{discount.qualifier.upper()}/{discount_id}"
    if dref != expected_ref or iref != expected_ref:
        raise UnsupportedInputError("selected market role does not bind both aliases to the same source curve")

    shifts = {(item.family, item.qualifier): item for item in case.shifts}
    ds = shifts.get(("DiscountCurves", discount.qualifier))
    ix = shifts.get(("IndexCurves", index.qualifier))
    if len(case.shifts) != 2 or ds is None or ix is None:
        raise UnsupportedInputError("stress must contain only the bound discount and index axes")
    if (ds.shift_type != "Absolute" or ix.shift_type != "Absolute" or ds.tenors != discount.tenors
            or ix.tenors != index.tenors or len(ds.values) != len(discount.tenors)
            or len(ix.values) != len(index.tenors) or ds.values != ix.values):
        raise UnsupportedInputError("absolute stress buckets must align and agree across curve aliases")
    helper_keys = tuple(RiskFactorKey("DISCOUNT_CURVE", discount.qualifier, {"pillar": tenor})
                        for tenor in discount.tenors)
    index_keys = tuple(RiskFactorKey("INDEX_CURVE", index.qualifier, {"tenor": tenor})
                       for tenor in index.tenors)
    target_shifts = {**dict(zip(helper_keys, ds.values, strict=True)),
                     **dict(zip(index_keys, ix.values, strict=True))}
    source_hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    market_hashes = dict(market.source_sha256)
    if not market_hashes:
        raise UnsupportedInputError("selected par-stress market has no source provenance")
    return PrivateParStressConversionRequest(
        case.name, discount.qualifier, index.qualifier, dref, iref, helper_keys, index_keys,
        target_shifts, params["stressZeroScenarioDataFile"], paths, source_hashes, market_hashes,
    )


def stage_private_par_stress_conversion(
    request: PrivateParStressConversionRequest,
    instruments: Sequence[RateParInstrument],
    base_market: BuiltMarket,
    curve_roles: Sequence[SpreadedParCurveRole],
    *, at_par: bool, lower_bound: float = -0.05, upper_bound: float = 0.10,
    accuracy: float = 1e-9,
) -> tuple[PrivateParStressConversionStage, PrivateParStressInversion]:
    """Run all source-bound helper knots and return in-memory discount/index shifts.

    The candidate inverter raises on unbracketed targets. It does not reproduce
    ORE's failed-root fallback-to-zero as success, and this function never writes.
    """
    if not isinstance(request, PrivateParStressConversionRequest):
        raise TypeError("private conversion stage requires its typed source request")
    request.verify_source_files()
    specs = tuple(instruments)
    if not specs or len({item.key for item in specs}) != len(specs):
        raise ValueError("private conversion requires unique resolved par helpers")
    discount_keys = tuple(item.key for item in specs if item.key.kind == "DISCOUNT_CURVE")
    index_keys = tuple(item.key for item in specs if item.key.kind == "INDEX_CURVE")
    if (discount_keys != request.helper_keys or index_keys != request.index_helper_keys):
        raise ValueError("resolved helper axes do not match the bound source tenor vectors")
    if tuple(key.coordinate_value("pillar") for key in discount_keys) != tuple(
            key.coordinate_value("pillar") for key in request.helper_keys):
        raise ValueError("resolved discount helper ordering differs from source sensitivity tenors")
    if tuple(key.coordinate_value("tenor") for key in index_keys) != tuple(
            key.coordinate_value("pillar") for key in request.helper_keys):
        raise ValueError("resolved index helper ordering differs from source sensitivity tenors")
    role_map = {(role.role, role.name): role for role in curve_roles}
    discount_role = role_map.get(("discount", request.discount_qualifier))
    index_role = role_map.get(("forward", request.index_qualifier))
    if (discount_role is None or index_role is None or len(role_map) != 2
            or discount_role.state != index_role.state
            or discount_role.state.curve_id != request.discount_curve_reference):
        raise ValueError("resolved par conversion roles do not match the source alias")
    inversion = invert_private_absolute_par_shifts(
        specs, base_market, (discount_role, index_role), discount_keys,
        {key: request.target_par_shifts[key] for key in discount_keys},
        at_par=at_par, lower_bound=lower_bound,
        upper_bound=upper_bound, accuracy=accuracy,
    )
    from dataclasses import replace
    solved = tuple(inversion.zero_shifts[key] for key in discount_keys)
    final_state = replace(discount_role.state, shifts=solved)
    final_roles = (
        SpreadedParCurveRole("discount", request.discount_qualifier, final_state,
                             discount_role.query_dates),
        SpreadedParCurveRole("forward", request.index_qualifier, final_state,
                             index_role.query_dates),
    )
    base_evaluation = evaluate_private_spreaded_par_quotes(
        specs, base_market, (discount_role, index_role), at_par=at_par)
    final_evaluation = evaluate_private_spreaded_par_quotes(
        specs, base_market, final_roles, at_par=at_par)
    zero_shifts = {key: inversion.zero_shifts[dkey]
                   for dkey, key in zip(discount_keys, discount_keys, strict=True)}
    zero_shifts.update({ikey: inversion.zero_shifts[dkey]
                        for dkey, ikey in zip(discount_keys, index_keys, strict=True)})
    targets = {key: base_evaluation.base_quotes[key] + request.target_par_shifts[key]
               for key in (*discount_keys, *index_keys)}
    recomputed = dict(final_evaluation.shifted_quotes)
    if set(zero_shifts) != {item.key for item in specs}:
        raise ValueError("converted source axes do not cover all resolved helper instruments")
    stage = PrivateParStressConversionStage(
        request.scenario_label, request.output_filename, zero_shifts, recomputed,
        targets, {key: date(value.year(), value.month(), value.dayOfMonth())
                  for key, value in final_evaluation.pillars.items()},
        {**{f"input:{k}": v for k, v in request.source_sha256.items()},
                  **{f"market:{k}": v for k, v in request.market_source_sha256.items()}},
    )
    return stage, inversion


__all__ = ["PrivateParStressConversionRequest", "PrivateParStressConversionStage",
           "bind_private_par_stress_conversion_request", "stage_private_par_stress_conversion"]
