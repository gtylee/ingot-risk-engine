"""Resolve the explicit single-forward/ATM-vol equity source and scenario nodes."""
from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import date
from math import isfinite, log, sqrt
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.domain.equity_option import EquityOptionContract
from ingot.market_types import ResolvedMarketRole
from ingot.adapters.risk_inputs.ore_equity_risk_source import EquityRiskSource, EquityRiskTerms
from ingot.market.ql_conventions import _day_counter, _source_calendar
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, QuoteKey, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class EquitySourceQuoteSpec:
    """Source market coordinate identity, independent of sensitivity scenarios."""

    underlying: str
    currency: str
    forecast_curve: str
    spot_quote: str
    forward_quote: str
    forward_date: ql.Date
    dividend_clock: str
    vol_quote: str
    vol_clock: str
    volatility_curve: str

    @property
    def quote_ids(self) -> set[str]:
        return {self.spot_quote, self.forward_quote, self.vol_quote}


@dataclass(frozen=True, slots=True)
class EquityRiskNodeSpec(EquitySourceQuoteSpec):
    shifts: tuple[ResolvedShift, ...]
    vol_expiry_dates: tuple[ql.Date, ...]
    dividend_simulated: bool


def _selected_config(root, section, tag, identifier):
    rows = [node for node in root.findall(f"./{section}/{tag}")
            if node.findtext("CurveId") == identifier]
    if len(rows) != 1:
        raise UnsupportedSensitivityError("selected equity source curve is missing or ambiguous")
    return rows[0]


def _shift(node):
    if node is None or any(c.get("key") for c in node):
        raise UnsupportedSensitivityError("equity sensitivity requires an unambiguous base shift")
    size = float(node.findtext("ShiftSize") or "nan")
    kind = (node.findtext("ShiftType") or "").lower()
    scheme = (node.findtext("ShiftScheme") or "Forward").lower()
    if not isfinite(size) or size <= 0 or kind not in {"relative", "absolute"} or scheme not in {"forward", "central", "backward"}:
        raise UnsupportedSensitivityError("unsupported equity sensitivity shift")
    return size, kind, scheme


def resolve_equity_source_quotes(
    contract: EquityOptionContract, *, asof: date, market: ResolvedMarketRole, config: ET.Element,
) -> EquitySourceQuoteSpec:
    """Bind one configured ForwardPrice equity and its one-point ATM volatility."""
    name, ccy = contract.underlying_id, contract.currency
    equity_ref = market.objects["EquityCurves"].values.get(name, "")
    vol_ref = market.objects["EquityVolatilities"].values.get(name, "")
    ep, vp = equity_ref.split("/"), vol_ref.split("/")
    if len(ep) != 3 or ep[:2] != ["Equity", ccy] or len(vp) != 3 or vp[:2] != ["EquityVolatility", ccy]:
        raise UnsupportedSensitivityError("equity market role identity differs from contract")
    equity = _selected_config(config, "EquityCurves", "EquityCurve", ep[2])
    vol = _selected_config(config, "EquityVolatilities", "EquityVolatility", vp[2])
    if equity.findtext("Currency") != ccy or vol.findtext("Currency") != ccy:
        raise UnsupportedSensitivityError("equity source curve currency differs from contract")
    if equity.findtext("Type") != "ForwardPrice" or vol.findtext("Dimension") != "ATM":
        raise UnsupportedSensitivityError("equity scope requires one forward and ATM volatility")
    quotes = [q.text for q in equity.findall("./Quotes/Quote")]
    spot = equity.findtext("SpotQuote")
    if (len(quotes) != 1 or not quotes[0] or spot != f"EQUITY/PRICE/{ep[2]}/{ccy}" or
            not quotes[0].startswith(f"EQUITY_FWD/PRICE/{ep[2]}/{ccy}/")):
        raise UnsupportedSensitivityError("equity forward or spot source identity is unsupported")
    forward = quotes[0]
    q_asof = ql.Date.from_date(asof)
    calendar = _source_calendar(equity.findtext("Calendar")) if equity.findtext("Calendar") else ql.NullCalendar()
    forward_date = calendar.advance(q_asof, ql.Period(forward.rsplit("/", 1)[-1]))
    forecast = equity.findtext("ForecastingCurve")
    if not forecast:
        raise UnsupportedSensitivityError("equity forecast curve is required")
    expiry_raw = (vol.findtext("Expiries") or "").split(",")
    if len(expiry_raw) != 1 or (vol.findtext("Strikes") or "").strip():
        raise UnsupportedSensitivityError("equity scope requires one flat ATM vol quote")
    vol_quote = f"EQUITY_OPTION/RATE_LNVOL/{vp[2]}/{ccy}/{expiry_raw[0].strip()}/ATMF"
    dividend_clock = equity.findtext("DayCounter") or "A365"
    vol_clock = vol.findtext("DayCounter") or "A365"
    _day_counter(dividend_clock); _day_counter(vol_clock)

    return EquitySourceQuoteSpec(name, ccy, forecast, spot, forward, forward_date,
                                 dividend_clock, vol_quote, vol_clock, vp[2])


def resolve_equity_risk_nodes(source: EquityRiskSource, terms: EquityRiskTerms) -> EquityRiskNodeSpec:
    contract = terms.contract
    name, ccy = contract.underlying_id, contract.currency
    request = source.request
    roles = resolve_market_roles(ET.parse(source.entrypoint).getroot(), request.market_config_file)
    market = roles["pricing"]
    for section in ("EquityCurves", "EquityVolatilities"):
        if (market.objects[section].values.get(name) !=
                roles.get("sensitivity", market).objects[section].values.get(name)):
            raise UnsupportedSensitivityError("equity pricing and sensitivity role differ")
    selected = resolve_equity_source_quotes(
        contract, asof=request.context.asof, market=market,
        config=ET.parse(request.curve_config_file).getroot())
    asof = ql.Date.from_date(request.context.asof)

    sensitivity = ET.parse(source.sensitivity_file).getroot()
    for pair in sensitivity.findall("./CrossGammaFilter/Pair"):
        prefixes = (pair.text or "").split(",")
        if any(part.strip().startswith(("EquitySpot", "EquityVolatility", "DividendYield"))
               for part in prefixes):
            raise UnsupportedSensitivityError("equity-specific configured cross-gamma is outside this scope")
    simulation = ET.parse(source.simulation_file).getroot()
    eqs = simulation.find("./Market/Equities")
    eqvol = simulation.find("./Market/EquityVolatilities")
    if eqs is None or name not in [n.text for n in eqs.findall("./Names/Name")]:
        raise UnsupportedSensitivityError("equity absent from source simulation market")
    dividend_simulated = (eqs.findtext("SimulateDividendYield") or "false").casefold() in {"true", "y", "1"}
    if dividend_simulated:
        raise UnsupportedSensitivityError("active equity dividend node simulation is outside this scope")
    if (eqvol is None or (eqvol.findtext("Simulate") or "false").casefold() not in {"true", "y", "1"}
            or (eqvol.findtext("SimulateATMOnly") or "false").casefold() not in {"true", "y", "1"}
            or name not in [n.text for n in eqvol.findall("./Names/Name")]):
        raise UnsupportedSensitivityError("equity source simulation requires active ATM volatility")
    vol_node = sensitivity.find(f"./EquityVolatilities/EquityVolatility[@equity='{name}']")
    spot_node = sensitivity.find(f"./EquitySpots/EquitySpot[@equity='{name}']")
    if vol_node is None or spot_node is None or (vol_node.findtext("ShiftStrikes") or "").strip():
        raise UnsupportedSensitivityError("equity scope requires explicit spot and ATM sensitivity shifts")
    vol_tenors = tuple(x.strip() for x in (vol_node.findtext("ShiftExpiries") or "").split(","))
    sim_tenors = tuple(x.strip() for x in (eqvol.findtext("Expiries") or "").split(","))
    if not vol_tenors or vol_tenors != sim_tenors or len(set(vol_tenors)) != len(vol_tenors):
        raise UnsupportedSensitivityError("equity simulation and sensitivity vol grids must align")
    vol_dates = tuple(asof + ql.Period(t) for t in vol_tenors)
    if any(b <= a for a, b in zip((asof, *vol_dates), vol_dates)):
        raise UnsupportedSensitivityError("equity vol expiry grid must be strictly increasing")
    spot_size, spot_kind, spot_scheme = _shift(spot_node)
    vol_size, vol_kind, vol_scheme = _shift(vol_node)
    spot_key = RiskFactorKey("EQUITY_SPOT", name)
    shifts = [ResolvedShift(spot_key, OREFactorLabel("EquitySpot", name, 0), QuoteKey(selected.spot_quote),
                            "EquityCurves", "spot", "currency_per_unit", ccy, "equity",
                            spot_size, spot_kind, spot_scheme)]
    for index, tenor in enumerate(vol_tenors):
        key = RiskFactorKey("EQUITY_VOLATILITY", name, {"expiry": tenor, "strike": "ATM"})
        shifts.append(ResolvedShift(
            key, OREFactorLabel("EquityVolatility", name, index),
            BuiltNodeKey(f"equity-volatility/{selected.volatility_curve}/{tenor}/ATM"), "EquityVolatilities",
            "lognormal_volatility", "decimal", ccy, "equity", vol_size, vol_kind, vol_scheme))
    return EquityRiskNodeSpec(
        **{axis.name: getattr(selected, axis.name) for axis in fields(EquitySourceQuoteSpec)},
        shifts=tuple(shifts), vol_expiry_dates=vol_dates, dividend_simulated=dividend_simulated)


def source_dividend_rate(spec: EquitySourceQuoteSpec, asof: ql.Date,
                         forecast_curve: ql.YieldTermStructure, values: Mapping[str, float]) -> float:
    spot, forward = values[spec.spot_quote], values[spec.forward_quote]
    time = _day_counter(spec.dividend_clock).yearFraction(asof, spec.forward_date)
    if min(spot, forward, time) <= 0:
        raise UnsupportedSensitivityError("equity forward and spot must be strictly positive")
    # ORE's single ForwardPrice node creates a flat dividend zero curve.
    return log(spot / forward) / time + forecast_curve.zeroRate(time, ql.Continuous, ql.Annual, True).rate()


def equity_volatility_at_expiry(spec: EquityRiskNodeSpec, asof: ql.Date, expiry: ql.Date,
                                values: Mapping[RiskFactorKey, float]) -> float:
    """Interpolate configured ATM node total variances, with flat-vol tails."""
    dc = _day_counter(spec.vol_clock)
    times = np.asarray([dc.yearFraction(asof, day) for day in spec.vol_expiry_dates])
    vols = np.asarray([values[shift.key] for shift in spec.shifts[1:]])
    time = dc.yearFraction(asof, expiry)
    if not np.isfinite(vols).all() or (vols < 0).any() or time <= 0:
        raise UnsupportedSensitivityError("equity ATM variance state is invalid")
    if time <= times[0]:
        return float(vols[0])
    if time >= times[-1]:
        return float(vols[-1])
    return sqrt(float(np.interp(time, times, times * vols**2)) / time)
