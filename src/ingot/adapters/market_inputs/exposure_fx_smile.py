"""Source-bound resolution of ORE FX ATM/RR/BF delta smile quotes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.market.fx_delta_smile import FxDeltaSmile
from ingot.market.fx_bfrr import FxBfrrPillar, FxBfrrSurface

from ingot.adapters.market_inputs.exposure_fx_vol import (
    ExposureFxVolSourceError, ExposureFxVolSources,
)


@dataclass(frozen=True, slots=True)
class ExposureFxSmileQuote:
    """One source-bound ORE ATM/RR/BF quote resolved to delta strike nodes."""

    pair: str
    curve_id: str
    tenor: str
    asof: date
    expiry: date
    spot_quote_id: str
    spot: float
    foreign_curve_reference: str
    domestic_curve_reference: str
    convention_id: str
    atm_convention: str
    delta_convention: str
    long_delta_convention: str
    long_atm_convention: str
    switch_tenor: str
    quote_ids: tuple[str, ...]
    quote_values: tuple[float, ...]
    smile: FxDeltaSmile
    source_sha256: tuple[tuple[str, str], ...]
    surface_calendar: str
    day_counter: str
    spot_days: int
    spot_calendar: str
    smile_interpolation: str
    time_interpolation: str
    time_weighting: str
    butterfly_style: str
    rr_favor: str
    butterfly_tolerance: float
    configured_deltas: tuple[float, ...]
    configured_expiries: tuple[str, ...]

    @property
    def nodes(self) -> tuple[tuple[float, float], ...]:
        return self.smile.strike_nodes()


def build_exposure_fx_smile_quote(
    sources: ExposureFxVolSources, pair: str, tenor: str, delta: float, *,
    domestic_discount_factor: float, foreign_discount_factor: float,
    domestic_discount_reference: str, foreign_discount_reference: str,
    role_name: str = "pricing",
) -> ExposureFxSmileQuote:
    """Resolve one raw ORE BFRR quote into a delta smile node set.

    Discount factors are explicit values from the caller's configured curves;
    their curve identities are checked against selected FX vol configuration.
    Market quote conventions (RR sign, ATM and delta type) are read from ORE XML.
    """
    import csv
    from ingot.adapters.ore_market_selection import resolve_market_roles
    from ingot.adapters.ore_exposure_source import _parameter, _configured_file
    from ingot.adapters.market_inputs.exposure_ccs_surface_market import _period
    from ingot.conventions.calendars import resolve_calendar

    path = {name: Path(getattr(sources, name)).resolve() for name in
            ("ore", "curveconfig", "todaysmarket", "market")}
    try:
        raw = {name: target.read_bytes() for name, target in path.items()}
        ore = ET.fromstring(raw["ore"])
        setup = ore.find("./Setup")
        if ore.tag != "ORE" or setup is None:
            raise ValueError("ORE Setup required")
        asof = date.fromisoformat(_parameter(setup, "asofDate"))
        config_input = Path(_parameter(setup, "inputPath", default="Input"))
        case_root = path["ore"].parent.parent if path["ore"].parent.name == "Input" else path["ore"].parent
        input_dir = (config_input if config_input.is_absolute() else case_root / config_input).resolve()
        for key, parameter in (("curveconfig", "curveConfigFile"),
                               ("todaysmarket", "marketConfigFile"),
                               ("market", "marketDataFile")):
            if _configured_file(input_dir, _parameter(setup, parameter), parameter) != path[key]:
                raise ValueError(f"{key} differs from configured raw source path")
        convention_path = _configured_file(
            input_dir, _parameter(setup, "conventionsFile"), "conventionsFile")
        convention_raw = convention_path.read_bytes()
        conventions = ET.fromstring(convention_raw)
        market_root = ET.fromstring(raw["todaysmarket"])
        selectors = [item for item in ore.findall("./Markets/Parameter")
                     if item.get("name") == role_name]
        if len(selectors) != 1 or not (selectors[0].text or "").strip():
            raise ValueError(f"requested ORE market role {role_name!r} is missing or duplicated")
        configuration = (selectors[0].text or "").strip()
        configs = [item for item in market_root.findall("./Configuration")
                   if item.get("id") == configuration]
        if len(configs) != 1:
            raise ValueError(f"selected market configuration {configuration!r} is missing or duplicated")
        default_configs = [item for item in market_root.findall("./Configuration")
                           if item.get("id") == "default"]
        if len(default_configs) > 1:
            raise ValueError("duplicate default market configuration")
        def selected_section(section):
            configured = configs[0].findtext(f"{section}Id")
            fallback = default_configs[0].findtext(f"{section}Id") if default_configs else None
            identifier = (configured or fallback or "default").strip()
            candidates = [item for item in market_root.findall(f"./{section}")
                          if item.get("id") == identifier]
            if len(candidates) != 1:
                raise ValueError(f"selected {section} configuration {identifier!r} is missing or duplicated")
            return candidates[0]
        fxvol_map = {item.get("pair"): (item.text or "").strip()
                     for item in selected_section("FxVolatilities").findall("FxVolatility")}
        spot_map = {item.get("pair"): (item.text or "").strip()
                    for item in selected_section("FxSpots").findall("FxSpot")}
        selected_section("DiscountingCurves")  # validate the selected market section exists
        pair = pair.strip().upper()
        tenor = tenor.strip().upper()
        if len(pair) != 6 or not pair.isalpha() or pair[:3] == pair[3:]:
            raise ValueError("explicit FX currency pair is required")
        surface_ref = fxvol_map.get(pair)
        spot_ref = spot_map.get(pair)
        if not surface_ref or spot_ref != f"FX/{pair[:3]}/{pair[3:]}":
            raise ValueError("selected FX volatility or spot mapping is absent or mismatched")
        curve_id = surface_ref.split("/")[-1]
        config = ET.fromstring(raw["curveconfig"])
        defs = [row for row in config.findall("./FXVolatilities/FXVolatility")
                if (row.findtext("CurveId") or "").strip() == curve_id]
        if len(defs) != 1:
            raise ValueError("selected FX volatility definition is missing or duplicated")
        node = defs[0]
        allowed_fields = {"CurveId", "CurveDescription", "Dimension", "SmileType",
                          "SmileInterpolation", "SmileDelta", "Conventions", "Expiries",
                          "FXSpotID", "FXForeignCurveID", "FXDomesticCurveID", "Calendar",
                          "DayCounter", "TimeInterpolation", "TimeWeighting",
                          "ButterflyErrorTolerance", "Report"}
        tags = [child.tag for child in node]
        if len(tags) != len(set(tags)) or set(tags) - allowed_fields:
            raise ValueError(f"unsupported or duplicate FX smile configuration fields: {sorted(set(tags)-allowed_fields)}")
        if (node.findtext("Dimension") or "").strip().casefold() != "smile":
            raise ValueError("selected FX volatility definition is not a smile surface")
        if (node.findtext("SmileType") or "").strip() != "BFRR":
            raise ValueError("only ORE BFRR smile quotes are supported")
        if (node.findtext("SmileInterpolation") or "").strip() != "Cubic":
            raise ValueError("only source-declared ORE Cubic smile configuration is recognized")
        convention_id = (node.findtext("Conventions") or "").strip()
        fxoption = [row for row in conventions.findall("./FxOption")
                    if (row.findtext("Id") or "").strip() == convention_id]
        if len(fxoption) != 1:
            raise ValueError(f"FX option convention {convention_id!r} is missing or ambiguous")
        conv = fxoption[0]
        fx_convention_id = (conv.findtext("FXConventionID") or "").strip()
        fx_conventions = [row for row in conventions.findall("./FX")
                          if (row.findtext("Id") or "").strip() == fx_convention_id]
        if len(fx_conventions) != 1:
            raise ValueError(f"FX spot convention {fx_convention_id!r} is missing or ambiguous")
        fx_conv = fx_conventions[0]
        try:
            spot_days = int((fx_conv.findtext("SpotDays") or "").strip())
        except ValueError as exc:
            raise ValueError("invalid FX spot settlement days") from exc
        if spot_days < 0:
            raise ValueError("FX spot settlement days must be nonnegative")
        spot_calendar_text = (fx_conv.findtext("AdvanceCalendar") or "").strip()
        spot_calendar_value = resolve_calendar(spot_calendar_text)
        if spot_calendar_value is None:
            raise ValueError(f"unsupported FX spot calendar {spot_calendar_text!r}")
        switch = (conv.findtext("SwitchTenor") or "0D").strip()
        is_long = _period(tenor) >= _period(switch)
        atm_tag = "LongTermAtmType" if is_long else "AtmType"
        delta_tag = "LongTermDeltaType" if is_long else "DeltaType"
        atm_raw = (conv.findtext(atm_tag) or conv.findtext("AtmType") or "").strip()
        delta_raw = (conv.findtext(delta_tag) or conv.findtext("DeltaType") or "").strip()
        atm_map = {"AtmFwd": "AtmForward", "AtmForward": "AtmForward",
                   "AtmSpot": "AtmSpot", "AtmDeltaNeutral": "AtmDeltaNeutral"}
        delta_map = {"Spot": "Spot", "Fwd": "Forward", "Forward": "Forward",
                     "PaSpot": "PaSpot", "PaFwd": "PaForward", "PaForward": "PaForward"}
        long_delta_raw = (conv.findtext("LongTermDeltaType") or delta_raw).strip()
        long_atm_raw = (conv.findtext("LongTermAtmType") or atm_raw).strip()
        atm_delta_tag = "LongTermAtmDeltaType" if is_long else "AtmDeltaType"
        atm_delta_raw = (conv.findtext(atm_delta_tag) or (long_delta_raw if is_long else delta_raw)).strip()
        if (atm_raw not in atm_map or delta_raw not in delta_map or atm_delta_raw not in delta_map
                or long_delta_raw not in delta_map or long_atm_raw not in atm_map):
            raise ValueError(f"unsupported ORE FX option convention {atm_raw}/{delta_raw}/{atm_delta_raw}")
        style = (conv.findtext("ButterflyStyle") or "Broker").strip()
        rr_direction = (conv.findtext("RiskReversalInFavorOf") or "Call").strip()
        if style not in {"Broker", "NonBroker"} or rr_direction not in {"Call", "Put"}:
            raise ValueError("unsupported butterfly style or RR direction")
        deltas = tuple(sorted(float(part.strip()) / 100.0 for part in
                              (node.findtext("SmileDelta") or "").split(",") if part.strip()))
        if not deltas or any(not 0 < d < 0.5 for d in deltas) or len(set(deltas)) != len(deltas):
            raise ValueError("configured SmileDelta values must be unique percentages between 0 and 50")
        requested_delta = float(delta)
        if requested_delta not in deltas:
            raise ValueError(f"requested delta {requested_delta:g} is not configured in SmileDelta")
        if (not node.findtext("FXForeignCurveID") or not node.findtext("FXDomesticCurveID")):
            raise ValueError("smile configuration must select both foreign and domestic curves")
        foreign_curve = node.findtext("FXForeignCurveID").strip()
        domestic_curve = node.findtext("FXDomesticCurveID").strip()
        if (foreign_discount_reference != foreign_curve
                or domestic_discount_reference != domestic_curve):
            raise ValueError("supplied discount factors do not identify the configured FX curves")
        yield_definitions = {}
        for definition in config.findall("./YieldCurves/YieldCurve"):
            cid, currency = definition.findtext("CurveId"), definition.findtext("Currency")
            if cid and currency:
                yield_definitions[f"Yield/{currency.strip()}/{cid.strip()}"] = currency.strip()
        if (yield_definitions.get(foreign_curve) != pair[:3]
                or yield_definitions.get(domestic_curve) != pair[3:]):
            raise ValueError("configured FX curve references are absent or have mismatched currencies")
        prefix = f"FX_OPTION/RATE_LNVOL/{pair[:3]}/{pair[3:]}/{tenor}/"
        quote_ids = tuple(prefix + part for part in ("ATM", f"{int(requested_delta*100)}BF",
                                                       f"{int(requested_delta*100)}RR"))
        # ORE market files occur in whitespace or CSV form. Parse both strictly.
        quote_rows = {}
        for line in raw["market"].decode("utf-8").splitlines():
            line = line.partition("#")[0].strip()
            if not line:
                continue
            fields = next(csv.reader([line])) if "," in line else line.split()
            if len(fields) != 3 or fields[1] not in quote_ids:
                continue
            if fields[0].replace("-", "") != asof.strftime("%Y%m%d") or fields[1] in quote_rows:
                raise ValueError(f"selected quote {fields[1]} is duplicated or has wrong date")
            quote_rows[fields[1]] = float(fields[2])
        if set(quote_rows) != set(quote_ids):
            missing = sorted(set(quote_ids) - quote_rows.keys())
            raise ValueError(f"selected FX smile quote is missing: {missing[0] if missing else 'duplicate'}")
        atm, bf, rr = (quote_rows[key] for key in quote_ids)
        if rr_direction == "Put":
            rr = -rr
        spot_quote = f"FX/RATE/{pair[:3]}/{pair[3:]}"
        spot_rows = [line for line in raw["market"].decode("utf-8").splitlines()
                     if spot_quote in line]
        spot_values = []
        for line in spot_rows:
            fields = next(csv.reader([line])) if "," in line else line.split()
            if len(fields) == 3 and fields[1] == spot_quote and fields[0].replace("-", "") == asof.strftime("%Y%m%d"):
                spot_values.append(float(fields[2]))
        if len(spot_values) != 1:
            raise ValueError("selected FX spot quote is missing or duplicated")
        spot = spot_values[0]
        calendar_text = (node.findtext("Calendar") or f"{pair[:3]},{pair[3:]}").strip()
        calendar = resolve_calendar(calendar_text)
        if calendar is None:
            raise ValueError(f"unsupported ORE FX calendar {calendar_text!r}")
        expiry = calendar.advance(ql.Date.from_date(asof), _period(tenor))
        expiry_date = date(expiry.year(), expiry.month(), expiry.dayOfMonth())
        from ingot.market.ql_conventions import _day_counter
        day_counter = _day_counter((node.findtext("DayCounter") or "A365").strip())
        time = day_counter.yearFraction(ql.Date.from_date(asof), expiry)
        time_weighting_node = node.find("TimeWeighting")
        time_weighting = ""
        if time_weighting_node is not None and ((time_weighting_node.text or "").strip()
                                                or list(time_weighting_node)):
            time_weighting = ET.tostring(time_weighting_node, encoding="unicode")
        expiries_text = (node.findtext("Expiries") or "").strip()
        configured_expiries = tuple(part.strip().upper() for part in expiries_text.split(",")
                                    if part.strip())
        smile_interpolation = (node.findtext("SmileInterpolation") or "Cubic").strip()
        time_interpolation = (node.findtext("TimeInterpolation") or "V").strip()
        try:
            butterfly_tolerance = float(node.findtext("ButterflyErrorTolerance") or "0.01")
        except ValueError as exc:
            raise ValueError("invalid ButterflyErrorTolerance") from exc
        smile = FxDeltaSmile(
            spot=spot, domestic_discount=domestic_discount_factor,
            foreign_discount=foreign_discount_factor, expiry_time=time,
            atm_volatility=atm, risk_reversal=rr, butterfly=bf,
            delta=requested_delta, delta_type=delta_map[delta_raw],
            atm_delta_type=delta_map[atm_delta_raw], atm_type=atm_map[atm_raw])
        hashes = {**{name: sha256(data).hexdigest() for name, data in raw.items()},
                  "conventions": sha256(convention_raw).hexdigest()}
        for name, target in path.items():
            if sha256(target.read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(f"{name} changed during FX smile assembly")
        if sha256(convention_path.read_bytes()).hexdigest() != hashes["conventions"]:
            raise ValueError("conventions changed during FX smile assembly")
        return ExposureFxSmileQuote(
            pair, curve_id, tenor, asof, expiry_date, spot_quote, spot, foreign_curve, domestic_curve,
            convention_id, atm_raw, delta_raw, delta_map[long_delta_raw], atm_map[long_atm_raw],
            switch, quote_ids, tuple(quote_rows[key] for key in quote_ids), smile,
            tuple(sorted(hashes.items())),
            calendar_text, (node.findtext("DayCounter") or "A365").strip(), spot_days,
            spot_calendar_text, smile_interpolation, time_interpolation, time_weighting,
            style, rr_direction, butterfly_tolerance, deltas, configured_expiries)
    except (OSError, UnicodeError, ET.ParseError, KeyError, ValueError, RuntimeError,
            ArithmeticError, TypeError) as exc:
        raise ExposureFxVolSourceError(str(exc)) from exc


def build_exposure_fx_bfrr_surface(
    sources: ExposureFxVolSources, pair: str, *, domestic_curve, foreign_curve,
    domestic_discount_reference: str, foreign_discount_reference: str,
    role_name: str = "pricing",
) -> FxBfrrSurface:
    """Build the configured multi-expiry BFRR surface from raw ORE inputs.

    The caller supplies the already-built ORE-selected yield curves by their
    exact configured references. The returned object implements ``blackVol``
    and can be passed to product/source pricing adapters as the FX vol term
    structure. Nonempty ORE TimeWeighting is rejected explicitly.
    """
    import csv
    from ingot.adapters.ore_exposure_source import _parameter
    from ingot.adapters.market_inputs.exposure_ccs_surface_market import _period
    from ingot.conventions.calendars import resolve_calendar
    from ingot.market.ql_conventions import _day_counter

    market_path = Path(sources.market).resolve()
    try:
        ore_root = ET.parse(sources.ore).getroot()
        asof = date.fromisoformat(_parameter(ore_root.find("Setup"), "asofDate"))
        pair = pair.strip().upper()
        prefix = f"FX_OPTION/RATE_LNVOL/{pair[:3]}/{pair[3:]}/"
        tenors = set()
        delta_values = set()
        for line in market_path.read_text(encoding="utf-8").splitlines():
            line = line.partition("#")[0].strip()
            if not line:
                continue
            fields = next(csv.reader([line])) if "," in line else line.split()
            if len(fields) != 3 or fields[0].replace("-", "") != asof.strftime("%Y%m%d"):
                continue
            if not fields[1].startswith(prefix):
                continue
            parts = fields[1][len(prefix):].split("/")
            if len(parts) != 2:
                continue
            if parts[1] == "ATM":
                tenors.add(parts[0].upper())
            elif parts[1].endswith(("BF", "RR")):
                try:
                    delta_values.add(int(parts[1][:-2]) / 100.0)
                except ValueError:
                    continue
        if not tenors or not delta_values:
            raise ValueError(f"no raw BFRR quotes found for {pair}")
        deltas = tuple(sorted(delta_values))
        # A first raw quote resolves all selected source conventions and axes.
        first_tenor = sorted(tenors)[0]
        first = build_exposure_fx_smile_quote(
            sources, pair, first_tenor, deltas[0], domestic_discount_factor=1.0,
            foreign_discount_factor=1.0, domestic_discount_reference=domestic_discount_reference,
            foreign_discount_reference=foreign_discount_reference, role_name=role_name)
        if first.configured_deltas != deltas:
            raise ValueError("raw market delta quotes differ from configured SmileDelta axes")
        if first.time_weighting:
            raise UnsupportedInputError("configured FX volatility time weighting is unsupported")
        allowed_tenors = set(first.configured_expiries)
        if "*" not in allowed_tenors:
            tenors &= allowed_tenors
        surface_calendar = resolve_calendar(first.surface_calendar)
        spot_calendar = resolve_calendar(first.spot_calendar)
        if surface_calendar is None or spot_calendar is None:
            raise UnsupportedInputError("unsupported BFRR surface or spot calendar")
        dc = _day_counter(first.day_counter)
        qasof = ql.Date.from_date(asof)
        ordered_tenors = sorted(
            tenors, key=lambda t: surface_calendar.advance(qasof, _period(t)))
        pillars = []
        resolved = []
        for tenor in ordered_tenors:
            expiry_qd = surface_calendar.advance(qasof, _period(tenor))
            expiry = date(expiry_qd.year(), expiry_qd.month(), expiry_qd.dayOfMonth())
            settle = spot_calendar.advance(expiry_qd, first.spot_days, ql.Days)
            spot_settle = spot_calendar.advance(qasof, first.spot_days, ql.Days)
            dom_df = domestic_curve.discount(settle) / domestic_curve.discount(spot_settle)
            for_df = foreign_curve.discount(settle) / foreign_curve.discount(spot_settle)
            try:
                row = [build_exposure_fx_smile_quote(
                    sources, pair, tenor, delta,
                    domestic_discount_factor=dom_df, foreign_discount_factor=for_df,
                    domestic_discount_reference=domestic_discount_reference,
                    foreign_discount_reference=foreign_discount_reference, role_name=role_name)
                    for delta in deltas]
            except ExposureFxVolSourceError as exc:
                if "*" in allowed_tenors and "selected FX smile quote is missing" in str(exc):
                    continue
                raise
            if any(q.expiry != expiry for q in row):
                raise ValueError("source expiry resolution differs between axes")
            if any(q.spot != first.spot for q in row):
                raise ValueError("FX spot quote differs across BFRR surface rows")
            resolved.append((tenor, row))
            pillars.append(FxBfrrPillar(
                expiry=expiry, atm_vol=row[0].smile.atm_volatility,
                butterflies=tuple(q.smile.butterfly for q in row),
                # Keep ORE's signed raw RR quote here. The full surface applies
                # RiskReversalInFavorOf itself; the single-row resolver has
                # already normalized the sign for its call-minus-put contract.
                risk_reversals=tuple(q.quote_values[2] for q in row),
                delta_type=row[0].smile.delta_type,
                atm_type=row[0].smile.atm_type,
                atm_delta_type=row[0].smile.atm_delta_type or row[0].smile.delta_type))
        switch_date = surface_calendar.advance(qasof, _period(first.switch_tenor))
        long_dt = first.long_delta_convention
        long_at = first.long_atm_convention
        return FxBfrrSurface(
            asof=asof, pillars=tuple(pillars), deltas=deltas, spot=first.spot,
            domestic_curve=domestic_curve, foreign_curve=foreign_curve,
            surface_calendar=surface_calendar, day_counter=dc,
            spot_calendar=spot_calendar, spot_days=first.spot_days,
            switch_date=date(switch_date.year(), switch_date.month(), switch_date.dayOfMonth()),
            long_delta_type=long_dt, long_atm_type=long_at,
            risk_reversal_in_favor=first.rr_favor,
            butterfly_style=first.butterfly_style,
            smile_interpolation=first.smile_interpolation,
            time_interpolation=first.time_interpolation,
            time_weighting=first.time_weighting,
            butterfly_error_tolerance=first.butterfly_tolerance)
    except (OSError, UnicodeError, ET.ParseError, KeyError, ValueError, RuntimeError,
            ArithmeticError, TypeError) as exc:
        raise ExposureFxVolSourceError(str(exc)) from exc
