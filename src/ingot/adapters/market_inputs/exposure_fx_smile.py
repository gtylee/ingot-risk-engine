"""Source-bound resolution of ORE FX ATM/RR/BF delta smile quotes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.market.fx_delta_smile import FxDeltaSmile

from ingot.adapters.market_inputs.exposure_fx_vol import (
    ExposureFxVolSourceError, ExposureFxVolSources,
)


@dataclass(frozen=True, slots=True)
class ExposureFxSmileQuote:
    """One source-bound ORE ATM/RR/BF quote resolved to delta strike nodes."""

    pair: str
    curve_id: str
    tenor: str
    expiry: date
    spot_quote_id: str
    spot: float
    foreign_curve_reference: str
    domestic_curve_reference: str
    convention_id: str
    atm_convention: str
    delta_convention: str
    quote_ids: tuple[str, ...]
    quote_values: tuple[float, ...]
    smile: FxDeltaSmile
    source_sha256: tuple[tuple[str, str], ...]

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
    Market quote conventions (RR sign, ATM and delta type) are read from ORE
    XML. This does not construct ORE's complete cubic time/strike surface.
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
        atm_delta_tag = "LongTermAtmDeltaType" if is_long else "AtmDeltaType"
        atm_delta_raw = (conv.findtext(atm_delta_tag) or delta_raw).strip()
        if atm_raw not in atm_map or delta_raw not in delta_map or atm_delta_raw not in delta_map:
            raise ValueError(f"unsupported ORE FX option convention {atm_raw}/{delta_raw}/{atm_delta_raw}")
        style = (conv.findtext("ButterflyStyle") or "Broker").strip()
        rr_direction = (conv.findtext("RiskReversalInFavorOf") or "Call").strip()
        if style != "Broker" or rr_direction not in {"Call", "Put"}:
            raise ValueError("only Broker butterfly and explicit Call/Put RR direction are supported")
        deltas = tuple(float(part.strip()) / 100.0 for part in
                       (node.findtext("SmileDelta") or "").split(",") if part.strip())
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
            pair, curve_id, tenor, expiry_date, spot_quote, spot, foreign_curve, domestic_curve,
            convention_id, atm_raw, delta_raw, quote_ids,
            tuple(quote_rows[key] for key in quote_ids), smile,
            tuple(sorted(hashes.items())))
    except (OSError, UnicodeError, ET.ParseError, KeyError, ValueError, RuntimeError,
            ArithmeticError, TypeError) as exc:
        raise ExposureFxVolSourceError(str(exc)) from exc
