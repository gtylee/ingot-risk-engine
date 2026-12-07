"""Raw MinimalSetup credit and funding adapter.

XML, quote identifiers and ORE role selection stay at this boundary. The
resulting direct-zero and SpreadCDS math is delegated to generic kernels.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.direct_zero import SelectedDirectZeroCurve, build_selected_direct_zero_curve
from ingot.adapters.ore_credit_input import parse_spread_cds_inputs
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.minimal_setup_request import MinimalSetupRequest
from ingot.adapters.minimal_setup_market import MinimalSetupRunMarketContext
from ingot.conventions.daycounts import day_counter
from ingot.credit.ore_spread_cds import (
    SpreadCdsCalibrationSpec, SpreadCdsConvention, SpreadQuote,
    calibrate_spread_cds, flat_hazard_curve,
)
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedMarketRole


@dataclass(frozen=True, slots=True)
class MarketObjectBinding:
    """One semantic source role resolved through an ORE market section."""
    semantic_role: str
    object_section: str
    object_key: str
    market_reference: str
    source_section_id: str


@dataclass(frozen=True, slots=True)
class MinimalSetupCreditFundingClosure:
    asof: date
    bank: ql.DefaultProbabilityTermStructure
    cpty_a: ql.DefaultProbabilityTermStructure
    cpty_b: ql.DefaultProbabilityTermStructure
    bank_recovery: float
    cpty_recovery: float
    funding_lend: ql.YieldTermStructure
    funding_borrow: ql.YieldTermStructure
    cds_discount: ql.YieldTermStructure
    bank_pillar: date
    cpty_pillar: date
    bank_hazard: float
    cpty_hazard: float
    resolved_market_role: ResolvedMarketRole
    market_object_roles: tuple[MarketObjectBinding, ...]
    quote_values: tuple[tuple[str, float], ...]
    quote_residual: float
    instrument_residual: float
    source_hashes: tuple[tuple[str, str], ...]

    @property
    def named_roles(self) -> tuple[tuple[str, str], ...]:
        """Pair view for report serialization; bindings remain the typed source."""
        return tuple((item.semantic_role, item.market_reference)
                     for item in self.market_object_roles)


def _read_sources(
    root: Path | MinimalSetupRequest,
) -> tuple[dict[str, bytes], dict[str, str]]:
    if isinstance(root, MinimalSetupRequest):
        root.validate_source_files()
    files: dict[str, bytes] = {}
    for name in ("curveconfig.xml", "conventions.xml", "todaysmarket.xml",
                 "market_20160205_flat.txt", "ore.xml"):
        path = ((root.ore_file if name == "ore.xml" else root.files[name])
                if isinstance(root, MinimalSetupRequest) else root / name)
        if path.is_symlink() or not path.is_file():
            raise UnsupportedInputError(f"MinimalSetup {name} must be a regular file")
        data = path.read_bytes()
        files[name] = data
    return files, {name: sha256(data).hexdigest() for name, data in files.items()}


def _one(root: ET.Element, path: str, label: str) -> ET.Element:
    found = root.findall(path)
    if len(found) != 1:
        raise UnsupportedInputError(f"MinimalSetup requires exactly one {label}")
    return found[0]


def _date_from_setup(data: bytes) -> date:
    try:
        root = ET.fromstring(data)
        text = (_one(root, "./Setup/Parameter[@name='asofDate']", "asof date").text or "").strip()
        return date.fromisoformat(text)
    except (ET.ParseError, ValueError) as exc:
        raise UnsupportedInputError("MinimalSetup asof date is invalid") from exc


def _resolve_role(
    source: Path | MinimalSetupRequest, files: dict[str, bytes], role: str,
) -> ResolvedMarketRole:
    if isinstance(source, MinimalSetupRequest):
        try:
            return source.resolved_market_roles[role]
        except KeyError as exc:
            raise UnsupportedInputError(f"MinimalSetup resolved market role {role!r} is missing") from exc
    try:
        run_root = ET.fromstring(files["ore.xml"])
        return resolve_market_roles(run_root, source / "todaysmarket.xml")[role]
    except Exception as exc:
        if isinstance(exc, UnsupportedInputError):
            raise
        raise UnsupportedInputError(f"cannot resolve MinimalSetup {role} market roles: {exc}") from exc


def _binding(role: ResolvedMarketRole, semantic: str, section: str, key: str,
             expected_reference: str) -> MarketObjectBinding:
    mapping = role.objects.get(section)
    if mapping is None or mapping.values.get(key) != expected_reference:
        raise UnsupportedInputError(
            f"MinimalSetup {semantic} role does not resolve to {expected_reference}")
    return MarketObjectBinding(semantic, section, key, mapping.values[key],
                               mapping.source_ids[key])


def _ql_calendar(value: str) -> ql.Calendar:
    calendars = {"WeekendsOnly": ql.WeekendsOnly, "TARGET": ql.TARGET}
    try:
        return calendars[value]()
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported source CDS calendar {value!r}") from exc


def _ql_day_counter(value: str) -> ql.DayCounter:
    counters = {"A360": ql.Actual360, "A365": ql.Actual365Fixed}
    try:
        return counters[value]()
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported source day counter {value!r}") from exc


def _ql_frequency(value: str) -> int:
    values = {"Annual": ql.Annual, "Semiannual": ql.Semiannual,
              "Quarterly": ql.Quarterly, "Monthly": ql.Monthly}
    try:
        return values[value]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported source CDS frequency {value!r}") from exc


def _ql_business_day(value: str) -> int:
    values = {"Following": ql.Following, "ModifiedFollowing": ql.ModifiedFollowing,
              "Preceding": ql.Preceding, "Unadjusted": ql.Unadjusted}
    try:
        return values[value]
    except KeyError as exc:
        raise UnsupportedInputError(f"unsupported source CDS payment convention {value!r}") from exc


def _ql_rule(value: str) -> int:
    if value == "TwentiethIMM":
        return ql.DateGeneration.TwentiethIMM
    if value == "Backward":
        return ql.DateGeneration.Backward
    raise UnsupportedInputError(f"unsupported source CDS date rule {value!r}")


def _boolean(value: str, label: str) -> bool:
    if value == "true":
        return True
    if value == "false":
        return False
    raise UnsupportedInputError(f"invalid source CDS {label} flag {value!r}")


def _quote_rows(data: bytes, asof: date, selected_ids: tuple[str, ...]) -> tuple[tuple[str, float], ...]:
    selected = set(selected_ids)
    values: dict[str, float] = {}
    for line in data.decode("utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if len(fields) != 3:
            raise UnsupportedInputError("MinimalSetup market rows must contain date, key, and value")
        day, key, raw = fields
        if key not in selected:
            continue
        if day != asof.strftime("%Y%m%d") or key in values:
            raise UnsupportedInputError(f"invalid or duplicate MinimalSetup quote {key!r}")
        try:
            value = float(raw)
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid MinimalSetup quote {key!r}") from exc
        if not isfinite(value):
            raise UnsupportedInputError(f"nonfinite MinimalSetup quote {key!r}")
        values[key] = value
    missing = selected - values.keys()
    if missing:
        raise UnsupportedInputError(f"missing MinimalSetup quote(s): {sorted(missing)}")
    return tuple((key, values[key]) for key in selected_ids)


def _hazard_configuration(config_bytes: bytes, market_role: ResolvedMarketRole,
                           market_bytes: bytes, asof: date
                           ) -> tuple[str, str, float, float, ql.DayCounter, bool]:
    key = "CPTY_A"
    ref = market_role.objects["DefaultCurves"].values.get(key)
    if ref != "Default/EUR/CPTY_A_SR_EUR":
        raise UnsupportedInputError("MinimalSetup CPTY hazard curve role differs from source")
    try:
        config = ET.fromstring(config_bytes)
    except ET.ParseError as exc:
        raise UnsupportedInputError("invalid MinimalSetup credit curve configuration") from exc
    node = _one(config, "./DefaultCurves/DefaultCurve[CurveId='CPTY_A_SR_EUR']", "CPTY hazard curve")
    fields = {child.tag: (child.text or "").strip() for child in node}
    allowed = {"CurveId", "CurveDescription", "Currency", "Type", "DiscountCurve", "DayCounter",
               "RecoveryRate", "Quotes", "Conventions", "Extrapolation"}
    tags = [child.tag for child in node]
    if (set(fields) - allowed or len(tags) != len(set(tags))
            or fields.get("Type") != "HazardRate" or fields.get("Currency") != "EUR"):
        raise UnsupportedInputError("unsupported MinimalSetup CPTY hazard configuration")
    if fields.get("DiscountCurve", ""):
        raise UnsupportedInputError("CPTY hazard curve requires an explicit empty discount dependency")
    recovery_id = fields.get("RecoveryRate", "")
    quote_nodes = node.findall("./Quotes/Quote")
    if (len(quote_nodes) != 1 or quote_nodes[0].attrib
            or not (quote_nodes[0].text or "").strip()):
        raise UnsupportedInputError("one required MinimalSetup CPTY hazard quote is required")
    quote_id = (quote_nodes[0].text or "").strip()
    if re.fullmatch(r"HAZARD_RATE/RATE/CPTY_A/SR/EUR/1Y", quote_id) is None:
        raise UnsupportedInputError("unsupported MinimalSetup CPTY hazard quote identifier")
    if re.fullmatch(r"RECOVERY_RATE/RATE/CPTY_A/SR/EUR", recovery_id) is None:
        raise UnsupportedInputError("unsupported MinimalSetup CPTY recovery quote identifier")
    convention_id = fields.get("Conventions", "")
    if convention_id != "CDS-STANDARD-CONVENTIONS":
        raise UnsupportedInputError("CPTY hazard convention reference differs from source")
    values = dict(_quote_rows(market_bytes, asof, (quote_id, recovery_id)))
    recovery = values[recovery_id]
    if not 0 <= recovery < 1:
        raise UnsupportedInputError("CPTY recovery must lie in [0, 1)")
    extrapolation_text = fields.get("Extrapolation", "true")
    if extrapolation_text not in {"true", "false"}:
        raise UnsupportedInputError("invalid CPTY hazard extrapolation flag")
    counter = _ql_day_counter(fields.get("DayCounter", ""))
    return quote_id, recovery_id, values[quote_id], recovery, counter, extrapolation_text == "true"


def build_minimal_setup_credit_funding_closure(
    source_input: Path | MinimalSetupRequest,
    *, market_context: MinimalSetupRunMarketContext | None = None,
) -> MinimalSetupCreditFundingClosure:
    """Resolve raw MinimalSetup roles and build source-bound credit/funding curves."""
    source = source_input if isinstance(source_input, MinimalSetupRequest) else Path(source_input)
    files, hashes = _read_sources(source)
    asof = _date_from_setup(files["ore.xml"])
    if market_context is not None:
        if not isinstance(source_input, MinimalSetupRequest):
            raise ValueError("run-scoped MinimalSetup market context requires its resolved request")
        market_context.validate(source_input)
        pricing = market_context.role("pricing").eur.snapshot.selected_market_role
        if pricing is None:
            raise UnsupportedInputError("resolved pricing market role is missing")
    else:
        pricing = _resolve_role(source, files, "pricing")
    bindings = (
        _binding(pricing, "credit:BANK", "DefaultCurves", "BANK", "Default/EUR/BANK_SR_EUR"),
        _binding(pricing, "credit:CPTY_A", "DefaultCurves", "CPTY_A", "Default/EUR/CPTY_A_SR_EUR"),
        _binding(pricing, "credit:CPTY_B", "DefaultCurves", "CPTY_B", "Default/EUR/CPTY_A_SR_EUR"),
        _binding(pricing, "funding:BANK_EUR_LEND", "YieldCurves", "BANK_EUR_LEND", "Yield/EUR/EUR1D"),
        _binding(pricing, "funding:BANK_EUR_BORROW", "YieldCurves", "BANK_EUR_BORROW", "Yield/EUR/EUR1D"),
    )
    if isinstance(source, MinimalSetupRequest):
        curve_config = source.files["curveconfig.xml"]
        conventions = source.files["conventions.xml"]
        market_data = source.files["market_20160205_flat.txt"]
    else:
        curve_config = source / "curveconfig.xml"
        conventions = source / "conventions.xml"
        market_data = source / "market_20160205_flat.txt"
    eur6m_role = _binding(pricing, "CDS discount", "IndexForwardingCurves",
                          "EUR-EURIBOR-6M", "Yield/EUR/EUR6M")
    if market_context is not None:
        role_market = market_context.role("pricing")
        snapshot = role_market.eur.snapshot
        discount_id = snapshot.currency_discount_curves["EUR"]
        if (snapshot.selected_market_role is None
                or snapshot.selected_market_role.objects["YieldCurves"].values.get(
                    "BANK_EUR_LEND") != f"Yield/EUR/{discount_id}"
                or snapshot.selected_market_role.objects["YieldCurves"].values.get(
                    "BANK_EUR_BORROW") != f"Yield/EUR/{discount_id}"):
            raise UnsupportedInputError(
                "resolved funding role does not share the selected EUR discount economics")
        eur1d_curve = role_market.eur.market.discount_curves["EUR"]
        eur6m_curve = role_market.eur.market.forwarding_curves["EUR-EURIBOR-6M"]
        eur1d_values = tuple((quote_id, snapshot.quote_values[quote_id])
                             for quote_id, _ in snapshot.curve_quotes[
                                 snapshot.currency_discount_curves["EUR"]])
        eur6m_values = tuple((quote_id, snapshot.quote_values[quote_id])
                             for quote_id, _ in snapshot.curve_quotes[
                                 snapshot.index_forward_curves["EUR-EURIBOR-6M"]])
        role_residuals = dict(role_market.eur.quote_residuals)
        if (not eur1d_values or not eur6m_values
                or any(abs(role_residuals.get(name, float("inf"))) > 1e-10
                       for name, _ in (*eur1d_values, *eur6m_values))):
            raise UnsupportedInputError("resolved EUR discount inputs lack source quote repricing")
        eur6m_curve_id = snapshot.index_forward_curves["EUR-EURIBOR-6M"]
        eur6m_currency = snapshot.curve_specs[eur6m_curve_id].currency
        eur6m_reference = pricing.objects["IndexForwardingCurves"].values[
            "EUR-EURIBOR-6M"]
    else:
        eur1d = build_selected_direct_zero_curve(asof=asof, market_role=pricing,
            object_section="YieldCurves", market_key="BANK_EUR_LEND", curve_config_file=curve_config,
            conventions_file=conventions, market_file=market_data)
        eur6m = build_selected_direct_zero_curve(asof=asof, market_role=pricing,
            object_section=eur6m_role.object_section, market_key=eur6m_role.object_key,
            curve_config_file=curve_config, conventions_file=conventions, market_file=market_data)
        expected_curve_sources = {
            "curveconfig.xml": hashes["curveconfig.xml"],
            "conventions.xml": hashes["conventions.xml"],
            market_data.name: hashes["market_20160205_flat.txt"],
        }
        for selected_curve in (eur1d, eur6m):
            if dict(selected_curve.source_sha256) != expected_curve_sources:
                raise UnsupportedInputError("direct-zero input changed after source validation")
        eur1d_curve, eur6m_curve = eur1d.result.curve, eur6m.result.curve
        eur1d_values, eur6m_values = eur1d.quote_values, eur6m.quote_values
        eur6m_currency, eur6m_reference = eur6m.currency, eur6m.market_reference

    try:
        bank_inputs = parse_spread_cds_inputs(
            asof=asof, curve_id="BANK_SR_EUR", curveconfig_xml=files["curveconfig.xml"].decode(),
            conventions_xml=files["conventions.xml"].decode(),
            market_text=files["market_20160205_flat.txt"].decode(), obligor="BANK")
        if (bank_inputs.currency != eur6m_currency
                or bank_inputs.discount_curve_id != eur6m_reference):
            raise UnsupportedInputError("BANK CDS discount curve differs from its resolved market role")
        spread_convention = bank_inputs.convention
        quote_specs = [SpreadQuote(ql.Period(quote.tenor_years, ql.Years), quote.spread)
                       for quote in bank_inputs.quotes]
        bank_convention = SpreadCdsConvention(
            spread_convention.settlement_days, spread_convention.calendar,
            spread_convention.frequency, spread_convention.payment_convention,
            spread_convention.date_generation_rule, spread_convention.coupon_day_counter,
            spread_convention.settles_accrual, spread_convention.pays_at_default_time,
            # The current source helper sets this QuantLib option outside XML.
            ql.Actual360(True),
        )
        bank_curve_config = _one(ET.fromstring(files["curveconfig.xml"]),
            "./DefaultCurves/DefaultCurve[CurveId='BANK_SR_EUR']", "BANK credit curve")
        bank_extrapolation_text = (bank_curve_config.findtext("./Extrapolation") or "true").strip().lower()
        if bank_extrapolation_text not in {"true", "false"}:
            raise UnsupportedInputError("invalid BANK CDS extrapolation flag")
        bank_result = calibrate_spread_cds(SpreadCdsCalibrationSpec(
            asof, tuple(quote_specs), bank_inputs.recovery,
            day_counter(bank_inputs.curve_day_count),
            ql.YieldTermStructureHandle(eur6m_curve), bank_convention,
            extrapolate=bank_extrapolation_text == "true"))
    except (ValueError, KeyError, ET.ParseError) as exc:
        if isinstance(exc, UnsupportedInputError):
            raise
        raise UnsupportedInputError(f"invalid MinimalSetup BANK SpreadCDS input: {exc}") from exc

    try:
        hazard_id, cpty_recovery_id, cpty_hazard, cpty_recovery, cpty_daycounter, cpty_extrapolate = _hazard_configuration(
            files["curveconfig.xml"], pricing, files["market_20160205_flat.txt"], asof)
    except ET.ParseError as exc:
        raise UnsupportedInputError("invalid MinimalSetup hazard source XML") from exc
    bank_curve = _one(ET.fromstring(files["curveconfig.xml"]),
                      "./DefaultCurves/DefaultCurve[CurveId='BANK_SR_EUR']", "BANK credit curve")
    bank_recovery_id = (bank_curve.findtext("./RecoveryRate") or "").strip()
    if not bank_recovery_id:
        raise UnsupportedInputError("BANK recovery quote reference is required")
    quote_values = (*tuple(zip(bank_inputs.source_quote_keys,
                               (quote.spread for quote in bank_inputs.quotes))),
                    (bank_recovery_id, bank_inputs.recovery),
                    (hazard_id, cpty_hazard), (cpty_recovery_id, cpty_recovery),
                    *eur1d_values, *eur6m_values)
    cpty_tenor = ql.Period(1, ql.Years)
    anchor = ql.Date.from_date(asof)
    cpty_date = ql.WeekendsOnly().advance(anchor, cpty_tenor, ql.Following, False)
    cpty_pillar = date(cpty_date.year(), cpty_date.month(), cpty_date.dayOfMonth())
    cpty_curve = flat_hazard_curve(asof, cpty_hazard, cpty_daycounter,
                                   extrapolate=cpty_extrapolate)
    return MinimalSetupCreditFundingClosure(
        asof, bank_result.curve, cpty_curve, cpty_curve, bank_inputs.recovery,
        cpty_recovery, eur1d_curve, eur1d_curve, eur6m_curve,
        bank_result.pillar_dates[-1], cpty_pillar, bank_result.effective_hazards[-1],
        cpty_hazard, pricing, bindings, tuple(quote_values), bank_result.quote_residuals[0],
        bank_result.instrument_residuals[0], tuple(sorted(hashes.items())))


__all__ = ["MarketObjectBinding", "MinimalSetupCreditFundingClosure",
           "build_minimal_setup_credit_funding_closure"]
