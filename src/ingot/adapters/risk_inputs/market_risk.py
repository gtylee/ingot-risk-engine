"""Read-only capability audit for original ORE MarketRisk sensitivity inputs."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.adapters.ore_xml import sensitivity_switch
from ingot.ore_definitions.sensitivity import FAMILIES
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class SpotSource:
    risk_pair: str
    source_quote: str | None
    relationship: str
    source_value: float | None
    shift_type: str | None = None
    shift_size: float | None = None
    shift_scheme: str | None = None


@dataclass(frozen=True, slots=True)
class InverseSpotBump:
    risk_pair: str
    source_quote: str
    base_source: float
    bumped_source: float
    relative_risk_shift: float
    representation: str = "inverse_built_spot"


@dataclass(frozen=True, slots=True)
class ConfiguredRiskShift:
    """Source-level factor settings retained for a bounded MarketRisk audit."""

    family: str
    qualifier: str
    shift_type: str
    shift_size: float
    shift_scheme: str
    buckets: tuple[str, ...]
    keyed_overrides: tuple[str, ...]
    has_par_conversion: bool


def inverse_spot_source_bump(source: SpotSource) -> InverseSpotBump:
    """Convert a relative inverse-node shift to its exact raw source value.

    This is a mapping diagnostic, not a quote-risk sensitivity or NPV.
    """
    relative_risk_shift = source.shift_size
    if (source.relationship != "inverse_built_spot" or source.source_quote is None
            or source.source_value is None or not isfinite(source.source_value)
            or source.source_value <= 0 or source.shift_type != "Relative"
            or source.shift_scheme != "Forward" or relative_risk_shift is None
            or not isfinite(relative_risk_shift) or relative_risk_shift <= 0):
        raise UnsupportedSensitivityError("positive inverse FX source and valid relative risk shift required")
    bumped = source.source_value / (1.0 + relative_risk_shift)
    if not isfinite(bumped) or bumped <= 0:
        raise UnsupportedSensitivityError("inverse FX source bump is not positive and finite")
    return InverseSpotBump(source.risk_pair, source.source_quote,
                           source.source_value, bumped, relative_risk_shift)


@dataclass(frozen=True, slots=True)
class MarketRiskAudit:
    entrypoint: Path
    sensitivity_config: Path | None
    active_analytics: tuple[str, ...]
    risk_families: tuple[str, ...]
    configured_shifts: tuple[ConfiguredRiskShift, ...]
    portfolio_trade_types: tuple[tuple[str, str], ...]
    unsupported_portfolio_trade_types: tuple[str, ...]
    source_sha256: tuple[tuple[str, str], ...]
    spots: tuple[SpotSource, ...]
    blockers: tuple[str, ...]

    @property
    def executable(self) -> bool:
        return not self.blockers

    def require_executable(self) -> None:
        if self.blockers:
            raise UnsupportedSensitivityError("original MarketRisk request is unsupported: "
                                              + "; ".join(self.blockers))


def _param(parent: ET.Element, name: str) -> str:
    node = parent.find(f"./Parameter[@name='{name}']")
    if node is None or not (node.text or "").strip():
        raise UnsupportedSensitivityError(f"missing original ORE parameter {name}")
    return node.text.strip()


def audit_market_risk_entrypoint(ore_xml: Path) -> MarketRiskAudit:
    """Inventory active controls and exact spot quote orientations, without pricing.

    The original ORE input may use risk families outside the narrow parser.
    Inspecting its source XML is read-only and does not imply those risks can
    be priced or reported by INGOT.
    """
    entrypoint = Path(ore_xml).resolve()
    root = ET.parse(entrypoint).getroot()
    if root.tag != "ORE":
        raise UnsupportedSensitivityError("original entrypoint must have an ORE root")
    setup = root.find("Setup")
    analytics = root.find("Analytics")
    if setup is None or analytics is None:
        raise UnsupportedSensitivityError("original entrypoint requires Setup and Analytics")
    case_root = entrypoint.parent.parent if entrypoint.parent.name.lower() == "input" else entrypoint.parent
    input_dir = (case_root / _param(setup, "inputPath")).resolve()
    active = tuple(node for node in analytics.findall("Analytic") if
                   (sensitivity_switch(node, "active") if node.get("type") == "sensitivity"
                    else (node.findtext("./Parameter[@name='active']") or "N").strip().upper() == "Y"))
    active_names = tuple(node.get("type", "") for node in active)
    blockers: list[str] = []
    unsupported_analytics = tuple(name for name in active_names if name not in {"npv", "cashflow"})
    if unsupported_analytics:
        blockers.append("unsupported active analytics: " + ", ".join(unsupported_analytics))
    sensitivity_nodes = tuple(node for node in active if node.get("type") == "sensitivity")
    if len(sensitivity_nodes) != 1:
        blockers.append("exactly one active sensitivity analytic is required")
        return MarketRiskAudit(entrypoint, None, active_names, (), (), (), (), (), (), tuple(blockers))
    sensitivity_node = sensitivity_nodes[0]
    for name in ("recalibrateModels", "parSensitivity", "outputJacobi"):
        node = sensitivity_node.find(f"./Parameter[@name='{name}']")
        enabled = (sensitivity_switch(sensitivity_node, name) if name == "parSensitivity"
                   else node is not None and (node.text or "").strip().upper() in {"Y", "TRUE", "1"})
        if enabled:
            blockers.append(f"unsupported active {name}")
    config_path = (input_dir / _param(sensitivity_node, "sensitivityConfigFile")).resolve()
    config = ET.parse(config_path).getroot()
    if config.tag != "SensitivityAnalysis":
        raise UnsupportedSensitivityError("sensitivity config must have SensitivityAnalysis root")
    families = tuple(dict.fromkeys(node.tag for node in config if node.tag.endswith("s") and
                                   node.tag not in {"ParConversionExcludes"}))
    unsupported = tuple(name for name in families if name not in FAMILIES)
    if unsupported:
        blockers.append("unsupported active risk families: " + ", ".join(unsupported))
    if config.findall(".//*[@key]"):
        blockers.append("keyed source shifts require explicit bucket resolution")
    if config.findall(".//ParConversion"):
        blockers.append("par conversion requires a supported quote-to-node Jacobian")

    configured_shifts: list[ConfiguredRiskShift] = []
    for family, (entry_name, qualifier_name, axes) in FAMILIES.items():
        for node in config.findall(f"./{family}/{entry_name}"):
            qualifier = (node.get(qualifier_name) or "").strip()
            def base(tag: str, default: str = "") -> str:
                child = next((item for item in node.findall(tag) if not item.get("key")), None)
                return (child.text or "").strip() if child is not None else default

            shift_type = base("ShiftType")
            shift_scheme = base("ShiftScheme", "Forward")
            try:
                shift_size = float(base("ShiftSize"))
            except ValueError as exc:
                raise UnsupportedSensitivityError(
                    f"invalid original risk shift size for {family}/{qualifier}") from exc
            if not isfinite(shift_size):
                raise UnsupportedSensitivityError(
                    f"non-finite original risk shift size for {family}/{qualifier}")
            buckets = tuple(part.strip() for axis in filter(None, axes.split(","))
                            for part in (node.findtext(axis) or "").split(",") if part.strip())
            keyed = tuple(f"{child.tag}[{child.get('key')}]:{(child.text or '').strip()}"
                          for tag in ("ShiftType", "ShiftSize", "ShiftScheme")
                          for child in node.findall(tag) if child.get("key"))
            configured_shifts.append(ConfiguredRiskShift(
                family, qualifier, shift_type, shift_size, shift_scheme,
                buckets, keyed, node.find("./ParConversion") is not None))

    portfolio_path = (input_dir / _param(setup, "portfolioFile")).resolve()
    portfolio = ET.parse(portfolio_path).getroot()
    if portfolio.tag != "Portfolio":
        raise UnsupportedSensitivityError("original MarketRisk portfolio must have a Portfolio root")
    portfolio_trade_types = tuple((trade.get("id", ""),
                                   (trade.findtext("./TradeType") or "").strip())
                                  for trade in portfolio.findall("./Trade"))
    supported_trade_types = {"Swap", "FxForward", "CapFloor"}
    unsupported_trade_types = tuple(sorted({kind for _, kind in portfolio_trade_types
                                            if kind not in supported_trade_types}))
    if unsupported_trade_types:
        blockers.append("unsupported portfolio trade types: " + ", ".join(unsupported_trade_types))
    source_sha256 = (
        ("entrypoint", sha256(entrypoint.read_bytes()).hexdigest()),
        ("sensitivity", sha256(config_path.read_bytes()).hexdigest()),
        ("portfolio", sha256(portfolio_path.read_bytes()).hexdigest()),
    )
    market_path = (input_dir / _param(setup, "marketDataFile")).resolve()
    asof = _param(setup, "asofDate").replace("-", "")
    quotes = {fields[1]: float(fields[2]) for line in market_path.read_text(encoding="utf-8").splitlines()
              if len(fields := line.partition("#")[0].split()) == 3 and fields[0] == asof}
    spots: list[SpotSource] = []
    for node in config.findall("./FxSpots/FxSpot"):
        pair = node.get("ccypair", "").upper()
        if len(pair) != 6 or not pair.isalpha() or pair[:3] == pair[3:]:
            raise UnsupportedSensitivityError("invalid original FX risk pair")
        direct = f"FX/RATE/{pair[:3]}/{pair[3:]}"
        inverse = f"FX/RATE/{pair[3:]}/{pair[:3]}"
        shift_type = (node.findtext("ShiftType") or "").strip()
        shift_scheme = (node.findtext("ShiftScheme") or "Forward").strip()
        try:
            shift_size = float((node.findtext("ShiftSize") or "").strip())
        except ValueError as exc:
            raise UnsupportedSensitivityError(f"invalid original FX risk shift size for {pair}") from exc
        if not isfinite(shift_size) or shift_size <= 0:
            raise UnsupportedSensitivityError(f"invalid original FX risk shift size for {pair}")
        if shift_type != "Relative" or shift_scheme != "Forward":
            blockers.append(f"FX risk {pair} shift type/scheme is unsupported")
        if direct in quotes:
            source = SpotSource(pair, direct, "direct_quote", quotes[direct],
                                shift_type, shift_size, shift_scheme)
        elif inverse in quotes:
            source = SpotSource(pair, inverse, "inverse_built_spot", quotes[inverse],
                                shift_type, shift_size, shift_scheme)
        else:
            source = SpotSource(pair, None, "unresolved", None,
                                shift_type, shift_size, shift_scheme)
            blockers.append(f"FX risk {pair} has no direct raw source quote")
        spots.append(source)
    return MarketRiskAudit(entrypoint, config_path, active_names, families,
                           tuple(configured_shifts), portfolio_trade_types,
                           unsupported_trade_types, source_sha256, tuple(spots), tuple(blockers))
