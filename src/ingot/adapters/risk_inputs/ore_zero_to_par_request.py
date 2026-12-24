"""Private typed binding for one source-selected spreaded zero-to-par case.

This binds the existing ORE XML definitions and selected market identities. It
does not register or dispatch the public zeroToParShift analytic.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping
import xml.etree.ElementTree as ET

from ingot.adapters.ore_xml import _param, _resolve
from ingot.errors import UnsupportedInputError
from ingot.market_types import MarketSnapshot
from ingot.ore_definitions.sensitivity import RiskDefinitionError, parse_sensitivity_xml
from ingot.ore_definitions.stress import parse_stress_xml
from ingot.risk_factors import RiskFactorKey
from ingot.reports.publication import report_filename


@dataclass(frozen=True, slots=True)
class PrivateZeroParAxis:
    """One XML-declared curve axis bound to a selected source curve."""

    role: Literal["discount", "index"]
    qualifier: str
    currency: str
    curve_id: str
    source_reference: str
    keys: tuple[RiskFactorKey, ...]
    tenors: tuple[str, ...]
    shift_type: str
    shift_size: float
    shift_scheme: str
    stress_shift_type: str
    stress_shifts: tuple[float, ...]
    market_role: str

    def __post_init__(self) -> None:
        if (not self.qualifier or not self.currency or not self.curve_id or not self.source_reference or not self.keys
                or len(self.keys) != len(self.tenors) or len(self.tenors) != len(self.stress_shifts)):
            raise ValueError("private zero-to-par axis identity and tenor vectors must align")
        if self.shift_type not in {"Absolute", "Relative"} or self.stress_shift_type != self.shift_type:
            raise ValueError("private zero-to-par stress and sensitivity shift types differ")
        if self.shift_scheme != "Forward":
            raise ValueError("private zero-to-par scope requires the declared Forward shift scheme")
        if self.shift_size <= 0:
            raise ValueError("private zero-to-par sensitivity shift size must be positive")


@dataclass(frozen=True, slots=True)
class PrivateZeroToParRequest:
    """Source-manifest-bound input for a single spreaded par-conversion case."""

    case_id: str
    discount: PrivateZeroParAxis
    index: PrivateZeroParAxis
    simulation_curve_tenors: tuple[str, ...]
    simulation_interpolation: str
    simulation_extrapolation: str
    par_shifts_filename: str
    source_paths: Mapping[str, Path]
    source_sha256: Mapping[str, str]
    market_source_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        if (not self.case_id or self.discount.role != "discount" or self.index.role != "index"
                or self.discount.curve_id != self.index.curve_id
                or self.discount.source_reference != self.index.source_reference):
            raise ValueError("private zero-to-par request requires one aliased discount/index curve")
        if not self.simulation_curve_tenors:
            raise ValueError("private zero-to-par simulation grid must be explicit")
        if not report_filename(self.par_shifts_filename):
            raise ValueError("private zero-to-par report filename must be a plain filename")
        paths, digests, market = (dict(self.source_paths), dict(self.source_sha256),
                                  dict(self.market_source_sha256))
        if not paths or set(paths) != set(digests) or not market:
            raise ValueError("private zero-to-par source manifest is incomplete")
        for digest in (*digests.values(), *market.values()):
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError("private zero-to-par source manifest contains an invalid digest")
        object.__setattr__(self, "source_paths", MappingProxyType(paths))
        object.__setattr__(self, "source_sha256", MappingProxyType(digests))
        object.__setattr__(self, "market_source_sha256", MappingProxyType(market))

    def verify_source_files(self) -> None:
        """Fail if any bound ORE entrypoint or dependency changed after binding."""
        for name, path in self.source_paths.items():
            if not path.is_file() or sha256(path.read_bytes()).hexdigest() != self.source_sha256[name]:
                raise UnsupportedInputError(f"zero-to-par source file changed after binding: {name}")


def _parameter_map(node: ET.Element) -> dict[str, str]:
    values: dict[str, str] = {}
    for child in node:
        if child.tag != "Parameter" or set(child.attrib) != {"name"}:
            raise UnsupportedInputError("zero-to-par analytic contains an unsupported parameter node")
        name, value = child.get("name", "").strip(), (child.text or "").strip()
        if not name or not value or name in values:
            raise UnsupportedInputError("zero-to-par analytic has an empty or duplicate parameter")
        values[name] = value
    allowed = {"active", "marketConfigFile", "stressConfigFile", "sensitivityConfigFile", "stressTest",
               "pricingEnginesFile", "scenarioOutputFile", "parShiftsFile"}
    if set(values) - allowed:
        raise UnsupportedInputError("zero-to-par analytic has an unsupported parameter")
    required = {"marketConfigFile", "stressConfigFile", "sensitivityConfigFile",
                "pricingEnginesFile", "parShiftsFile"}
    if not required <= set(values):
        raise UnsupportedInputError("zero-to-par analytic is missing an explicit dependency file")
    return values


def _parse_scope_stress(path: Path):
    """Reuse the strict stress parser after checking ORE's empty placeholders."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedInputError(f"zero-to-par stress XML is invalid: {exc}") from exc
    if root.tag != "StressTesting":
        raise UnsupportedInputError("stressConfigFile must have a StressTesting root")
    # The pinned ORE fixture writes these empty product sections. They carry no
    # shifts; nonempty instances remain outside this private request contract.
    empty_placeholders = {"RecoveryRates", "SecuritySpreads", "SurvivalProbabilities"}
    for case in root.findall("./StressTest"):
        for child in tuple(case):
            if child.tag not in empty_placeholders:
                continue
            if child.attrib or list(child) or (child.text or "").strip():
                raise UnsupportedInputError("zero-to-par stress contains an unsupported active placeholder")
            case.remove(child)
    try:
        return parse_stress_xml(ET.tostring(root, encoding="unicode"))
    except RiskDefinitionError as exc:
        raise UnsupportedInputError(f"zero-to-par stress XML is invalid: {exc}") from exc


def bind_private_zero_to_par_request(ore_file: Path, market: MarketSnapshot) -> PrivateZeroToParRequest:
    """Bind the narrow spreaded XML scope to typed selected-market identities.

    Every dependency is named by the ORE analytic and hashed at bind time. The
    selected EUR/index labels are discovered from the sensitivity XML and the
    caller's existing ``MarketSnapshot``; no market or fixture names are
    inserted by this module.
    """
    if not isinstance(market, MarketSnapshot):
        raise TypeError("zero-to-par binding requires the selected MarketSnapshot")
    ore_file = Path(ore_file).resolve()
    try:
        root = ET.parse(ore_file).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedInputError(f"cannot read zero-to-par entrypoint: {exc}") from exc
    if root.tag != "ORE":
        raise UnsupportedInputError("zero-to-par entrypoint must have an ORE root")
    setup = root.find("./Setup")
    analytics = root.find("./Analytics")
    if setup is None or analytics is None:
        raise UnsupportedInputError("zero-to-par entrypoint lacks Setup or Analytics")
    case_nodes = [node for node in analytics.findall("./Analytic")
                  if node.get("type") == "zeroToParShift"]
    if len(case_nodes) != 1:
        raise UnsupportedInputError("entrypoint must select exactly one zeroToParShift analytic")
    params = _parameter_map(case_nodes[0])
    if params.get("active", "N").upper() != "Y":
        raise UnsupportedInputError("zeroToParShift analytic must be explicitly active")
    if any(node is not case_nodes[0] and _param(node, "active", "N").upper() == "Y"
           for node in analytics.findall("./Analytic")):
        raise UnsupportedInputError("zeroToParShift private scope cannot piggyback another active analytic")

    case_root = ore_file.parent.parent if ore_file.parent.name.casefold() == "input" else ore_file.parent
    input_dir = _resolve(case_root, _param(setup, "inputPath", "Input"))
    paths = {"ore": ore_file, **{name: _resolve(input_dir, params[param]) for name, param in (
        ("simulation", "marketConfigFile"), ("stress", "stressConfigFile"),
        ("sensitivity", "sensitivityConfigFile"), ("pricing_engines", "pricingEnginesFile"),
    )}}
    paths["conventions"] = _resolve(input_dir, _param(setup, "conventionsFile"))
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise UnsupportedInputError(f"zero-to-par dependency file is absent: {missing[0]}")
    source_hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    market_hashes = dict(market.source_sha256)
    if not market_hashes:
        raise UnsupportedInputError("selected market snapshot has no source manifest")

    try:
        sensitivity = parse_sensitivity_xml(paths["sensitivity"])
        stress = _parse_scope_stress(paths["stress"])
        simulation_root = ET.parse(paths["simulation"]).getroot()
    except (OSError, ET.ParseError, RiskDefinitionError) as exc:
        raise UnsupportedInputError(f"zero-to-par dependency XML is invalid: {exc}") from exc
    if not sensitivity.use_spreaded_term_structures or not stress.use_spreaded_term_structures:
        raise UnsupportedInputError("zero-to-par scope requires spreaded sensitivity and stress definitions")
    if len(stress.cases) != 1:
        raise UnsupportedInputError("zero-to-par scope requires exactly one stress case")
    case_id = params.get("stressTest", "")
    # ORE conversion iterates the stress cases. This route supports one only;
    # an explicit selector does not make a multi-case source equivalent.
    selector_nodes = [p for p in case_nodes[0].findall("./Parameter") if p.get("name") == "stressTest"]
    if not selector_nodes:
        case_id = stress.cases[0].name
    elif len(selector_nodes) != 1 or not (selector_nodes[0].text or "").strip():
        raise UnsupportedInputError("zero-to-par stress selector is invalid")
    selected = [case for case in stress.cases if case.name == case_id]
    if len(selected) != 1:
        raise UnsupportedInputError("zero-to-par stress selector does not identify one source case")
    case = selected[0]
    if case.par_ir_curves or case.par_cap_floor_volatilities or case.par_survival_probability:
        raise UnsupportedInputError("par-stress conversion flags are outside the private spreaded scope")

    shifts = tuple(sensitivity.shifts)
    discount_defs = [item for item in shifts if item.family == "DiscountCurves"]
    index_defs = [item for item in shifts if item.family == "IndexCurves"]
    if len(shifts) != 2 or len(discount_defs) != 1 or len(index_defs) != 1:
        raise UnsupportedInputError("private spreaded scope requires exactly one discount and one index axis")
    discount_def, index_def = discount_defs[0], index_defs[0]
    if (not discount_def.par_conversion_xml
            or discount_def.par_conversion_xml != index_def.par_conversion_xml):
        raise UnsupportedInputError("discount/index par helper definitions are not the same source conversion")
    stress_by_identity = {(item.family, item.qualifier): item for item in case.shifts}
    if len(stress_by_identity) != 2 or len(case.shifts) != 2:
        raise UnsupportedInputError("private spreaded scope requires exactly two matching stress curve axes")

    def bind_axis(definition, *, role: Literal["discount", "index"]) -> PrivateZeroParAxis:
        stress_family = "DiscountCurves" if role == "discount" else "IndexCurves"
        scenario = stress_by_identity.get((stress_family, definition.qualifier))
        if scenario is None or scenario.tenors != definition.tenors or len(scenario.values) != len(definition.tenors):
            raise UnsupportedInputError("stress shift buckets do not match the declared sensitivity axis")
        if (scenario.shift_type != definition.shift_type or definition.shift_scheme != "Forward"
                or definition.shift_size <= 0 or definition.shift_size is None):
            raise UnsupportedInputError("stress and sensitivity shift definitions are unsupported or differ")
        if role == "discount":
            currency = definition.qualifier.upper()
            curve_id = market.currency_discount_curves.get(currency)
            kind, coordinate, market_role = "DISCOUNT_CURVE", "pillar", "DiscountingCurves"
        else:
            index_name = definition.qualifier
            curve_id = market.index_forward_curves.get(index_name)
            spec = market.curve_specs.get(curve_id) if curve_id is not None else None
            currency = spec.currency.upper() if spec is not None else ""
            kind, coordinate, market_role = "INDEX_CURVE", "tenor", "IndexForwardingCurves"
        if not curve_id or curve_id not in market.curve_specs:
            raise UnsupportedInputError("sensitivity axis does not resolve to a configured selected source curve")
        selected_role = market.selected_market_role
        mapping = selected_role.objects.get(market_role) if selected_role is not None else None
        source_reference = mapping.values.get(definition.qualifier) if mapping is not None else None
        parts = source_reference.split("/") if isinstance(source_reference, str) else ()
        if (len(parts) != 3 or parts[0] != "Yield" or parts[1].upper() != currency
                or parts[2] != curve_id):
            raise UnsupportedInputError("selected market role lacks the exact source curve reference")
        curve_spec = market.curve_specs[curve_id]
        if curve_spec.currency.upper() != currency:
            raise UnsupportedInputError("sensitivity currency differs from selected source curve identity")
        keys = tuple(RiskFactorKey(kind, definition.qualifier,
                                   {coordinate: tenor}) for tenor in definition.tenors)
        return PrivateZeroParAxis(role, definition.qualifier, currency, curve_id, source_reference, keys,
                                  definition.tenors, definition.shift_type, definition.shift_size,
                                  definition.shift_scheme, scenario.shift_type,
                                  tuple(scenario.values), market_role)

    discount, index = bind_axis(discount_def, role="discount"), bind_axis(index_def, role="index")
    if discount.curve_id != index.curve_id:
        raise UnsupportedInputError("discount and index axes do not alias one selected source curve")
    sim = simulation_root.find("./Market")
    if simulation_root.tag != "Simulation" or sim is None:
        raise UnsupportedInputError("zero-to-par marketConfigFile must be a Simulation market")
    currency_nodes = sim.findall("./Currencies/Currency")
    simulation_discount_currencies = tuple((node.text or "").strip().upper() for node in currency_nodes)
    if (not simulation_discount_currencies or any(not currency for currency in simulation_discount_currencies)
            or len(set(simulation_discount_currencies)) != len(simulation_discount_currencies)
            or simulation_discount_currencies != (discount.currency.upper(),)):
        raise UnsupportedInputError(
            "simulation discount currency set must exactly match the bound discount axis")
    curve_configs = sim.findall("./YieldCurves/Configuration")
    defaults = [node for node in curve_configs if node.get("curve", "") == ""]
    if len(defaults) != 1:
        raise UnsupportedInputError("zero-to-par simulation market needs one default yield-curve configuration")
    config = defaults[0]
    simulation_tenors = tuple(part.strip() for part in (config.findtext("Tenors") or "").split(",")
                              if part.strip())
    sim_indices = tuple((node.text or "").strip() for node in sim.findall("./Indices/Index")
                        if (node.text or "").strip())
    if not simulation_tenors or sim_indices != (index.qualifier,):
        raise UnsupportedInputError("simulation market index/grid differs from the selected par curve scope")
    if market.currency_discount_curves.get(discount.qualifier) != index.curve_id:
        raise UnsupportedInputError("selected discount mapping differs from the index curve alias")
    return PrivateZeroToParRequest(
        case_id, discount, index, simulation_tenors,
        (config.findtext("Interpolation") or "").strip(),
        (config.findtext("Extrapolation") or "").strip(),
        params["parShiftsFile"], paths, source_hashes, market_hashes,
    )


__all__ = ["PrivateZeroParAxis", "PrivateZeroToParRequest", "bind_private_zero_to_par_request"]
