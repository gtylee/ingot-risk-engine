"""Resolve configured ORE direct hazard curves for the MPOR XVA adapter."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
import json
import re
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.scenario_inputs.ore_mpor_predecessor import OreMporPredecessorRun
from ingot.errors import UnsupportedInputError
from ingot.scenario_identity import canonical_day_counter


@dataclass(frozen=True, slots=True)
class OreSourceHazardCurve:
    """A selected, raw-input HazardRate curve and its exact ORE bindings."""

    curve_reference: str
    curve_id: str
    currency: str
    asof: date
    hazard_dates: tuple[date, ...]
    hazard_rates: tuple[float, ...]
    clock_id: str
    curve: ql.HazardRateCurve
    recovery: float
    quote_keys: tuple[str, ...]
    market_role_configuration: str
    market_role_source_id: str
    source_digest: str
    engine_interpolation: str = "BackwardFlat"
    extrapolation_enabled: bool = True

    def __post_init__(self) -> None:
        dates = tuple(self.hazard_dates)
        rates = tuple(float(value) for value in self.hazard_rates)
        if (not dates or self.curve_reference != f"Default/{self.currency}/{self.curve_id}"
                or self.asof != dates[0] or len(dates) != len(rates)
                or any(a >= b for a, b in zip(dates, dates[1:]))
                or any(not isfinite(value) or value < 0.0 for value in rates)
                or canonical_day_counter(self.clock_id)
                != canonical_day_counter(self.curve.dayCounter().name())
                or self.curve.referenceDate() != _qdate(self.asof)):
            raise ValueError("source hazard curve metadata differs from its QuantLib curve")
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "hazard_dates", dates)
        object.__setattr__(self, "hazard_rates", rates)
        object.__setattr__(self, "clock_id", canonical_day_counter(self.clock_id))

    def survival(self, value: date) -> float:
        if type(value) is not date:
            raise ValueError("hazard survival query must be a calendar date")
        return float(self.curve.survivalProbability(
            _qdate(value), self.extrapolation_enabled,
        ))


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _from_qdate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _tenor(value: str) -> ql.Period:
    match = re.fullmatch(r"(0|[1-9][0-9]*)([DWMY])", value.strip().upper())
    if match is None:
        raise UnsupportedInputError(f"unsupported direct hazard quote tenor {value!r}")
    length = int(match.group(1))
    unit = {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}[match.group(2)]
    return ql.Period(length, unit)


def _source_hazard_curve(
    *, curve_config_text: str, conventions_text: str, market_text: str,
    asof: date, curve_reference: str, role_configuration: str,
    role_source_id: str,
) -> OreSourceHazardCurve:
    """Build the configured direct hazard-rate curve using QuantLib BackwardFlat."""
    if not curve_reference.startswith("Default/"):
        raise UnsupportedInputError("selected ORE default-curve reference must use Default/<ccy>/<id>")
    parts = curve_reference.split("/")
    if len(parts) != 3 or not all(parts):
        raise UnsupportedInputError("selected ORE default-curve reference is malformed")
    currency, curve_id = parts[1].upper(), parts[2]
    try:
        curve_root = ET.fromstring(curve_config_text)
        convention_root = ET.fromstring(conventions_text)
    except ET.ParseError as exc:
        raise UnsupportedInputError("selected ORE credit XML is malformed") from exc
    candidates = [node for node in curve_root.findall("./DefaultCurves/DefaultCurve")
                  if (node.findtext("CurveId") or "").strip() == curve_id]
    if len(candidates) != 1:
        raise UnsupportedInputError("selected ORE default curve must resolve to one configured definition")
    node = candidates[0]
    allowed = {"CurveId", "CurveDescription", "Currency", "Type", "DiscountCurve",
               "DayCounter", "RecoveryRate", "Quotes", "Conventions", "Extrapolation"}
    tags = [child.tag for child in node]
    if set(tags) - allowed or len(tags) != len(set(tags)):
        raise UnsupportedInputError("selected ORE default curve contains unsupported or duplicate material fields")

    def required(parent: ET.Element, tag: str) -> str:
        found = parent.findall(f"./{tag}")
        if len(found) != 1 or not (found[0].text or "").strip():
            raise UnsupportedInputError(f"selected ORE default curve requires exactly one {tag}")
        return (found[0].text or "").strip()

    if required(node, "Type") != "HazardRate":
        raise UnsupportedInputError("MPOR CVA source adapter supports direct HazardRate curves only")
    if required(node, "Currency").upper() != currency:
        raise UnsupportedInputError("selected default-curve currency differs from its market reference")
    try:
        dc = ql.Actual365Fixed() if canonical_day_counter(required(node, "DayCounter")) == "ACT/365F" else \
             ql.Actual360() if canonical_day_counter(required(node, "DayCounter")) == "ACT/360" else None
    except ValueError as exc:
        raise UnsupportedInputError("selected hazard curve day count is unsupported") from exc
    if dc is None:
        raise UnsupportedInputError("selected hazard curve day count must be ACT/365F or ACT/360")

    convention_id = required(node, "Conventions")
    convention_nodes = [item for item in convention_root.iter("CDS")
                        if (item.findtext("Id") or "").strip() == convention_id]
    if len(convention_nodes) != 1:
        raise UnsupportedInputError("selected hazard curve requires one named CDS convention")
    calendar_name = required(convention_nodes[0], "Calendar")
    calendars = {"WeekendsOnly": ql.WeekendsOnly, "TARGET": ql.TARGET}
    if calendar_name not in calendars:
        raise UnsupportedInputError(f"unsupported hazard quote calendar {calendar_name!r}")
    calendar = calendars[calendar_name]()

    quote_nodes = node.findall("./Quotes/Quote")
    quote_keys = tuple((item.text or "").strip() for item in quote_nodes)
    if (not quote_keys or any(not key or item.attrib for key, item in zip(quote_keys, quote_nodes))
            or len(set(quote_keys)) != len(quote_keys)):
        raise UnsupportedInputError("selected hazard curve requires unique explicit non-optional quote keys")
    prefix = quote_keys[0].rsplit("/", 1)[0]
    if any(key.rsplit("/", 1)[0] != prefix for key in quote_keys):
        raise UnsupportedInputError("selected hazard quote basket mixes quote identities")
    quote_terms = []
    for key in quote_keys:
        key_parts = key.split("/")
        if (len(key_parts) != 6 or key_parts[0] != "HAZARD_RATE"
                or key_parts[-2].upper() != currency):
            raise UnsupportedInputError("selected hazard quote identity or currency is unsupported")
        quote_terms.append((key, _tenor(key_parts[-1])))
    recovery_key = required(node, "RecoveryRate")
    if recovery_key != "RECOVERY_RATE/" + prefix.split("/", 1)[1]:
        raise UnsupportedInputError("selected recovery quote does not match the hazard quote identity")
    market_keys = set(quote_keys) | {recovery_key}
    observed: dict[str, float] = {}
    for line in market_text.splitlines():
        row = line.partition("#")[0].split()
        if not row:
            continue
        if len(row) != 3:
            raise UnsupportedInputError("selected raw market rows must contain date, key and value")
        raw_date, key, raw_value = row
        if raw_date != asof.strftime("%Y%m%d") or key not in market_keys:
            continue
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid selected hazard market quote {key!r}") from exc
        if not isfinite(value):
            raise UnsupportedInputError(f"non-finite selected hazard market quote {key!r}")
        if key in observed and observed[key] != value:
            raise UnsupportedInputError(f"conflicting duplicate selected hazard market quote {key!r}")
        observed[key] = value
    missing = market_keys - set(observed)
    if missing:
        raise UnsupportedInputError(f"selected hazard market quotes are missing: {sorted(missing)}")
    recovery = observed[recovery_key]
    if not 0.0 <= recovery < 1.0:
        raise UnsupportedInputError("selected hazard recovery must lie in [0, 1)")

    dated = sorted((calendar.advance(_qdate(asof), tenor, ql.Following, False),
                    observed[key], key) for key, tenor in quote_terms)
    if any(a[0] == b[0] for a, b in zip(dated, dated[1:])):
        raise UnsupportedInputError("selected hazard quote tenors resolve to duplicate calendar dates")
    if dated[0][0] != _qdate(asof):
        dated.insert(0, (_qdate(asof), dated[0][1], "<ORE synthetic asof point>"))
    dates = [item[0] for item in dated]
    hazards = [item[1] for item in dated]
    if any(not isfinite(value) or value < 0.0 for value in hazards):
        raise UnsupportedInputError("selected direct hazard quotes must be finite and nonnegative")
    extrapolation = (node.findtext("Extrapolation") or "true").strip().lower()
    if extrapolation not in {"true", "false"}:
        raise UnsupportedInputError("selected hazard curve extrapolation must be true or false")
    try:
        curve = ql.HazardRateCurve(dates, hazards, dc, calendar)
        if extrapolation == "true":
            curve.enableExtrapolation()
    except (RuntimeError, ValueError) as exc:
        raise UnsupportedInputError(f"selected ORE hazard curve could not be built: {exc}") from exc
    digest = sha256(json.dumps({
        "curve_reference": curve_reference,
        "role_configuration": role_configuration,
        "role_source_id": role_source_id,
        "curve_config": sha256(curve_config_text.encode()).hexdigest(),
        "conventions": sha256(conventions_text.encode()).hexdigest(),
        "market": sha256(market_text.encode()).hexdigest(),
        "quote_keys": quote_keys,
        "recovery_key": recovery_key,
    }, sort_keys=True).encode()).hexdigest()
    hazard_dates = tuple(_from_qdate(value) for value in dates)
    return OreSourceHazardCurve(
        curve_reference, curve_id, currency, asof, hazard_dates,
        tuple(hazards), dc.name(), curve, recovery, quote_keys,
        role_configuration, role_source_id, digest,
        extrapolation_enabled=extrapolation == "true",
    )


def build_ore_mpor_source_hazard_curve(
    run: OreMporPredecessorRun, netting_set_id: str,
) -> OreSourceHazardCurve:
    """Resolve the selected pricing-role counterparty hazard curve from raw files."""
    if not isinstance(run, OreMporPredecessorRun):
        raise TypeError("source-calibrated ORE MPOR predecessor run is required")
    run.assert_sources_unchanged()
    if not isinstance(netting_set_id, str) or not netting_set_id.strip():
        raise ValueError("one source netting-set ID is required")
    raw_roles = resolve_market_roles(
        ET.parse(run.source.ore_xml).getroot(), run.source_files["marketConfigFile"])
    consumer_roles = resolve_market_roles(
        ET.parse(run.source_files["consumerOreXml"]).getroot(),
        run.source_files["marketConfigFile"],
    )
    try:
        selected_role = raw_roles["pricing"]
        consumer_role = consumer_roles["pricing"]
        runtime_role = run.source.market_roles["pricing"]
    except KeyError as exc:
        raise UnsupportedInputError("selected ORE pricing default-curve role is missing") from exc
    if selected_role != runtime_role or selected_role != consumer_role:
        raise UnsupportedInputError(
            "producer, consumer and runtime pricing roles differ from the selected raw ORE market configuration")
    mapping = selected_role.objects.get("DefaultCurves")
    if mapping is None or mapping.object_type != "DefaultCurves":
        raise UnsupportedInputError("selected pricing role lacks a coherent DefaultCurves mapping")
    try:
        reference = mapping.values[netting_set_id]
        source_id = mapping.source_ids[netting_set_id]
    except KeyError as exc:
        raise UnsupportedInputError(
            f"selected pricing role has no default-curve mapping for {netting_set_id!r}") from exc
    return _source_hazard_curve(
        curve_config_text=run.source_files["curveConfigFile"].read_text(),
        conventions_text=run.source_files["conventionsFile"].read_text(),
        market_text=run.source_files["marketDataFile"].read_text(),
        asof=run.source.asof, curve_reference=reference,
        role_configuration=selected_role.selected_configuration,
        role_source_id=source_id,
    )



__all__ = ["OreSourceHazardCurve", "build_ore_mpor_source_hazard_curve"]
