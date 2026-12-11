"""Source-bound resolution of ORE FX ATM/RR/BF delta smile quotes."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql
from ingot.errors import UnsupportedInputError

from ingot.market.fx_bfrr import FxBfrrPillar, FxBfrrSurface

from ingot.adapters.market_inputs.exposure_fx_smile_quote import (
    ExposureFxSmileQuote, build_exposure_fx_smile_quote,
)
from ingot.adapters.market_inputs.exposure_fx_vol_types import (
    ExposureFxVolSourceError, ExposureFxVolSources,
)
def build_exposure_fx_bfrr_surface(
    sources: ExposureFxVolSources, pair: str, *, domestic_curve, foreign_curve,
    domestic_discount_reference: str, foreign_discount_reference: str,
    role_name: str = "pricing",
) -> FxBfrrSurface:
    """Build the configured multi-expiry BFRR surface from raw ORE inputs.

    The caller supplies the already-built ORE-selected yield curves by their
    exact configured references. The returned Python surface implements
    ``blackVol`` for standalone smile queries; it is not a QuantLib
    ``BlackVolTermStructure`` and the source FX option pricer rejects it.
    Nonempty ORE TimeWeighting is rejected explicitly.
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
            butterfly_error_tolerance=first.butterfly_tolerance,
            quote_duplicates=first.quote_duplicates)
    except (OSError, UnicodeError, ET.ParseError, KeyError, ValueError, RuntimeError,
            ArithmeticError, TypeError) as exc:
        raise ExposureFxVolSourceError(str(exc)) from exc
