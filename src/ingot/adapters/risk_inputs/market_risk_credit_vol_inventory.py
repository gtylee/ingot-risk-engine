"""Source-built CDS volatility and base-correlation configuration factors."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.inventory_sources import InventorySources
from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.adapters.risk_inputs.market_risk_rates_fx_scope import build_market_risk_rates_fx_scope
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.source_binding import bind_source_file
from ingot.risk_factors import OREFactorLabel, QuoteKey, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class ConfiguredCreditVolFactor:
    shift: ResolvedShift
    base_value: float
    shift_size: float


@dataclass(frozen=True, slots=True)
class ConfiguredCreditVolInventory:
    entries: tuple[ConfiguredCreditVolFactor, ...]
    omitted_factors: tuple[str, ...] = ()


def _list(value: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in (value or "").replace("\n", " ").split(",") if part.strip())


def _named_market_value(market: ET.Element, configuration: str, section: str,
                        tag: str, attribute: str, name: str) -> str | None:
    configs = market.findall(f"./Configuration[@id='{configuration}']")
    if len(configs) > 1:
        raise UnsupportedSensitivityError(f"duplicate selected market configuration {configuration!r}")
    defaults = market.findall("./Configuration[@id='default']")
    if len(defaults) > 1:
        raise UnsupportedSensitivityError("duplicate default market configuration")
    config = configs[0] if configs else None
    default = defaults[0] if defaults else None
    selector = section + "Id"
    selected_ids = config.findall(selector) if config is not None else []
    default_ids = default.findall(selector) if default is not None else []
    if len(selected_ids) > 1 or len(default_ids) > 1:
        raise UnsupportedSensitivityError(f"duplicate {selector} selector")
    section_id = ((selected_ids[0].text or "").strip() if selected_ids else "") or \
                 ((default_ids[0].text or "").strip() if default_ids else "default")

    def rows(identifier: str) -> dict[str, str]:
        matches = market.findall(f"./{section}[@id='{identifier}']")
        if len(matches) > 1:
            raise UnsupportedSensitivityError(f"duplicate {section} section {identifier!r}")
        output: dict[str, str] = {}
        if not matches:
            return output
        for child in matches[0]:
            key, value = (child.get(attribute) or "").strip(), (child.text or "").strip()
            if child.tag != tag or set(child.attrib) != {attribute} or not key or not value or key in output:
                raise UnsupportedSensitivityError(f"invalid {section} mapping")
            output[key] = value
        return output
    fallback = rows((default_ids[0].text or "").strip() if default_ids and default_ids[0].text else "default")
    chosen = rows(section_id)
    return chosen.get(name, fallback.get(name))


def _selected_curves(scope, section: str, tag: str, sensitivity_names: tuple[str, ...], simulation_names: tuple[str, ...]):
    root = ET.parse(scope.entrypoint).getroot()
    roles = resolve_market_roles(root, scope.request.market_config_file)
    market_source = bind_source_file(scope.request.market_config_file, "market configuration")
    market = ET.fromstring(market_source.contents)
    sim_role, risk_role = roles.get("simulation", roles["pricing"]), roles.get("sensitivity", roles["pricing"])
    resolved = {}
    omitted = []
    for name in sorted(set(sensitivity_names)):
        if name not in simulation_names:
            omitted.append(name)
            continue
        refs = [_named_market_value(market, role.selected_configuration, section, tag, "name", name)
                for role in (sim_role, risk_role)]
        if not refs[0] or refs[0] != refs[1]:
            omitted.append(name)
            continue
        prefix, _, curve_id = refs[0].partition("/")
        if prefix != ("CDSVolatility" if section == "CDSVolatilities" else "BaseCorrelation") or not curve_id:
            omitted.append(name)
            continue
        resolved[name] = curve_id
    market_source_now = bind_source_file(market_source.path, "market configuration")
    if market_source_now.sha256 != market_source.sha256:
        raise UnsupportedSensitivityError("market configuration changed during credit-vol inventory construction")
    return resolved, tuple(omitted), market_source.sha256


def build_configured_cds_vol_inventory(ore_xml: Path, *, trade_ids: tuple[str, ...],
                                       market_only_par: bool = False,
                                       sources: InventorySources | None = None) -> ConfiguredCreditVolInventory:
    bind = bind_source_file if sources is None else sources.bind
    read_quotes = read_ore_market_quotes if sources is None else sources.market_quotes
    scope = build_market_risk_rates_fx_scope(ore_xml, trade_ids=trade_ids,
                                             market_only_par=market_only_par)
    simulation, sensitivity = ET.parse(scope.simulation_file).getroot(), ET.parse(scope.sensitivity_file).getroot()
    curve_source = bind(scope.request.curve_config_file, "curve configuration")
    curves = ET.fromstring(curve_source.contents)
    sim = simulation.find("./Market/CDSVolatilities")
    sim_names = tuple((n.text or "").strip() for n in sim.findall("./Names/Name")) if sim is not None else ()
    sim_expiries = _list(sim.findtext("Expiries")) if sim is not None else ()
    sensitivity_rows = sensitivity.findall("./CDSVolatilities/CDSVolatility")
    shifted_names = tuple((n.get("name") or "").strip() for n in sensitivity_rows)
    if any(not n for n in shifted_names) or len(set(shifted_names)) != len(shifted_names):
        raise UnsupportedSensitivityError("CDS volatility factors have empty or duplicate names")
    mappings, omitted_names, _market_digest = _selected_curves(
        scope, "CDSVolatilities", "CDSVolatility", shifted_names, sim_names)
    entries, omitted = [], [f"CDSVolatility/{name}" for name in omitted_names]
    market_data = bind(scope.request.market_data_file, "market data")
    dc = ql.Actual365Fixed()
    asof = ql.Date.from_date(scope.request.context.asof)
    for node in sensitivity_rows:
        name = node.get("name", "").strip()
        curve_id = mappings.get(name)
        if not curve_id:
            continue
        configs = [x for x in curves.findall("./CDSVolatilities/CDSVolatility")
                   if (x.findtext("CurveId") or "").strip() == curve_id]
        if len(configs) != 1:
            omitted.append(f"CDSVolatility/{name}")
            continue
        config = configs[0]
        source_expiries = _list(config.findtext("Expiries"))
        if not source_expiries or len(set(source_expiries)) != len(source_expiries):
            omitted.append(f"CDSVolatility/{name}")
            continue
        quote_name = (config.findtext("QuoteName") or curve_id).strip()
        quote_ids = {expiry: f"INDEX_CDS_OPTION/RATE_LNVOL/{quote_name}/{expiry}"
                     for expiry in source_expiries}
        quotes, _duplicates = read_quotes(
            market_data.path, scope.request.context.asof, set(quote_ids.values()), require_all=False)
        if any(qid not in quotes or not isfinite(quotes[qid]) or quotes[qid] <= 0 for qid in quote_ids.values()):
            omitted.append(f"CDSVolatility/{name}")
            continue
        sim_decay = ((sim.findtext("ReactionToTimeDecay") or "").strip().casefold()
                     if sim is not None else "")
        shift_expiries = _list(node.findtext("ShiftExpiries")) or sim_expiries
        kind = (node.findtext("ShiftType") or "").strip().casefold()
        try:
            size = float(node.findtext("ShiftSize") or "nan")
        except ValueError as exc:
            raise UnsupportedSensitivityError("invalid CDS volatility shift size") from exc
        if kind not in {"absolute", "relative"} or not isfinite(size) or size <= 0:
            raise UnsupportedSensitivityError("unsupported CDS volatility shift")
        if sim_decay != "forwardvariance" or not set(shift_expiries) <= set(sim_expiries):
            omitted.append(f"CDSVolatility/{name}")
            continue
        source_dates = {period: asof + ql.Period(period) for period in source_expiries}
        source_times = {p: dc.yearFraction(asof, day) for p, day in source_dates.items()}
        if any(source_times[right] <= source_times[left]
               for left, right in zip(source_expiries, source_expiries[1:])):
            omitted.append(f"CDSVolatility/{name}")
            continue
        last_expiry = source_expiries[-1]
        last_time = source_times[last_expiry]
        # This bounded route matches the public native curve: exact source
        # expiries, plus flat-forward-variance extrapolation beyond the last.
        if any((target not in source_times and
                (sim_decay != "forwardvariance"
                 or dc.yearFraction(asof, asof + ql.Period(target)) <= last_time))
               for target in shift_expiries):
            omitted.append(f"CDSVolatility/{name}")
            continue
        for index, expiry in enumerate(shift_expiries):
            day = asof + ql.Period(expiry)
            t = dc.yearFraction(asof, day)
            if expiry in source_times:
                value = quotes[quote_ids[expiry]]
            elif t > last_time:
                value = quotes[quote_ids[last_expiry]] * sqrt(last_time / t)
            else:
                omitted.append(f"CDSVolatility/{name}")
                break
            applied = value * size if kind == "relative" else size
            key = RiskFactorKey("CDS_VOLATILITY", name, {"pillar": f"{expiry}/ATM"})
            shift = ResolvedShift(key, OREFactorLabel("CDSVolatility", name, index),
                                  QuoteKey(quote_ids.get(expiry, quote_ids[last_expiry])),
                                  "CDSVolatilities", "lognormal_volatility", "decimal", None,
                                  "credit", size, kind, (node.findtext("ShiftScheme") or "Forward").strip().casefold())
            entries.append(ConfiguredCreditVolFactor(shift, value, applied))
    if len({x.shift.key for x in entries}) != len(entries):
        raise UnsupportedSensitivityError("duplicate CDS volatility configuration key")
    if bind_source_file(curve_source.path, "curve configuration").sha256 != curve_source.sha256:
        raise UnsupportedSensitivityError("curve configuration changed during CDS volatility inventory")
    if bind_source_file(market_data.path, "market data").sha256 != market_data.sha256:
        raise UnsupportedSensitivityError("market data changed during CDS volatility inventory")
    return ConfiguredCreditVolInventory(tuple(entries), tuple(sorted(set(omitted))))


def build_configured_base_correlation_inventory(ore_xml: Path, *, trade_ids: tuple[str, ...],
                                                market_only_par: bool = False,
                                                sources: InventorySources | None = None) -> ConfiguredCreditVolInventory:
    bind = bind_source_file if sources is None else sources.bind
    read_quotes = read_ore_market_quotes if sources is None else sources.market_quotes
    scope = build_market_risk_rates_fx_scope(ore_xml, trade_ids=trade_ids,
                                             market_only_par=market_only_par)
    simulation, sensitivity = ET.parse(scope.simulation_file).getroot(), ET.parse(scope.sensitivity_file).getroot()
    curve_source = bind(scope.request.curve_config_file, "curve configuration")
    curves = ET.fromstring(curve_source.contents)
    sim = simulation.find("./Market/BaseCorrelations")
    sim_names = tuple((n.text or "").strip() for n in sim.findall("./IndexNames/IndexName")) if sim is not None else ()
    sim_terms = _list(sim.findtext("Terms")) if sim is not None else ()
    sim_levels = _list(sim.findtext("DetachmentPoints")) if sim is not None else ()
    rows = sensitivity.findall("./BaseCorrelations/BaseCorrelation")
    names = tuple((n.get("indexName") or "").strip() for n in rows)
    if any(not n for n in names) or len(set(names)) != len(names):
        raise UnsupportedSensitivityError("base correlation factors have empty or duplicate names")
    mappings, omitted_names, _market_digest = _selected_curves(scope, "BaseCorrelations", "BaseCorrelation", names, sim_names)
    market_data = bind(scope.request.market_data_file, "market data")
    entries, omitted = [], [f"BaseCorrelation/{name}" for name in omitted_names]
    for node in rows:
        name = node.get("indexName", "").strip()
        curve_id = mappings.get(name)
        if not curve_id:
            continue
        configs = [x for x in curves.findall("./BaseCorrelations/BaseCorrelation")
                   if (x.findtext("CurveId") or "").strip() == curve_id]
        if len(configs) != 1:
            omitted.append(f"BaseCorrelation/{name}")
            continue
        config = configs[0]
        curve_terms = _list(config.findtext("Terms"))
        curve_levels = _list(config.findtext("DetachmentPoints"))
        shift_terms, shift_levels = _list(node.findtext("ShiftTerms")), _list(node.findtext("ShiftLossLevels"))
        simulated = (sim is not None and
                     (sim.findtext("Simulate") or "").strip().casefold() in {"true", "y", "1"})
        if not (simulated and curve_terms and curve_levels and shift_terms and shift_levels
                and shift_terms == curve_terms == sim_terms
                and shift_levels == curve_levels == sim_levels):
            omitted.append(f"BaseCorrelation/{name}")
            continue
        if len(shift_terms) != 1:
            omitted.append(f"BaseCorrelation/{name}")
            continue
        quote_name = (config.findtext("QuoteName") or curve_id).strip()
        quote_ids = {level: f"CDS_INDEX/BASE_CORRELATION/{quote_name}/{shift_terms[0]}/{level}"
                     for level in shift_levels}
        quotes, _duplicates = read_quotes(
            market_data.path, scope.request.context.asof, set(quote_ids.values()), require_all=False)
        try:
            size = float(node.findtext("ShiftSize") or "nan")
        except ValueError as exc:
            raise UnsupportedSensitivityError("invalid base correlation shift size") from exc
        kind = (node.findtext("ShiftType") or "").strip().casefold()
        if kind != "absolute" or not isfinite(size) or size <= 0:
            raise UnsupportedSensitivityError("base correlation inventory requires an absolute positive shift")
        for level_index, level in enumerate(shift_levels):
            quote_id, base = quote_ids[level], quotes.get(quote_ids[level])
            if base is None or not isfinite(base):
                omitted.append(f"BaseCorrelation/{name}")
                continue
            canonical_level = format(float(level), ".15g")
            key = RiskFactorKey("BASE_CORRELATION", name,
                                {"pillar": f"{canonical_level}/{shift_terms[0]}"})
            shift = ResolvedShift(key, OREFactorLabel("BaseCorrelation", name, level_index),
                                  QuoteKey(quote_id), "BaseCorrelations", "base_correlation",
                                  "decimal", None, "credit", size, kind,
                                  (node.findtext("ShiftScheme") or "Forward").strip().casefold())
            entries.append(ConfiguredCreditVolFactor(shift, base, size))
    if len({x.shift.key for x in entries}) != len(entries):
        raise UnsupportedSensitivityError("duplicate base correlation configuration key")
    if bind_source_file(curve_source.path, "curve configuration").sha256 != curve_source.sha256:
        raise UnsupportedSensitivityError("curve configuration changed during base correlation inventory")
    if bind_source_file(market_data.path, "market data").sha256 != market_data.sha256:
        raise UnsupportedSensitivityError("market data changed during base correlation inventory")
    return ConfiguredCreditVolInventory(tuple(entries), tuple(sorted(set(omitted))))
