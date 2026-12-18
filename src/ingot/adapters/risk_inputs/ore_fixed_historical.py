"""Replay one archived ORE historical window on selected fixed-leg and FX roles."""
import csv
from dataclasses import replace
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.ore_physical_fx_market import (
    build_eur_usd_physical_market, is_local_fixed,
)
from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_xml import _date_ore, _param
from ingot.conventions.calendars import resolve_calendar
from ingot.adapters.risk_inputs.ore_historical_fx import replay_historical_fx
from ingot.errors import UnsupportedInputError
from ingot.market.contracts import compile_cashflow_specs
from ingot.market.evaluation import evaluate_cashflows
from ingot.pricing import price
from ingot.market.tenor_discount_spread import TenorDiscountSpread
from ingot.ore_definitions.xml_reader import parse_simulation_xml


def _ql(day):
    return ql.Date(day.day, day.month, day.year)


def _window(calendar, horizon, first_end, last_end, start, end, available_at, cutoff, asof):
    if any(type(day) is not date for day in (first_end, last_end, start, end, asof)):
        raise TypeError("historical window requires civil dates")
    if any(not isinstance(time, datetime) or time.utcoffset() is None for time in (available_at, cutoff)):
        raise TypeError("historical availability and as-of cutoff require explicit time zones")
    # The archive is date-only. Require availability after the entire ending date.
    if (not start < end < available_at.date() or available_at > cutoff
            or cutoff.date() != asof or not first_end <= end <= last_end
            or start < calendar.advance(_ql(first_end), -horizon, ql.Days).to_date()
            or not calendar.isBusinessDay(_ql(start))
            or calendar.advance(_ql(start), horizon, ql.Days).to_date() != end):
        raise UnsupportedInputError("historical window is unavailable or outside the configured calendar and period")


def _read_window(path, factor_keys, start, end):
    observations = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        columns = next(reader, ())
        if columns != ["Date", "Scenario", "Numeraire", *factor_keys]:
            raise UnsupportedInputError("archive columns must match the complete ordered scenario inventory")
        previous = date.min
        for row in reader:
            if len(row) != len(columns):
                raise UnsupportedInputError("incomplete historical scenario row")
            day = datetime.strptime(row[0], "%d/%m/%Y").date()
            if day <= previous:
                raise UnsupportedInputError("historical scenario dates must be unique and ascending")
            previous = day
            if day in (start, end):
                if row[1] != "1" or float(row[2]) != 1.:
                    raise UnsupportedInputError("historical record needs one unweighted absolute scenario per date")
                levels = tuple(map(float, row[3:]))
                if any(not isfinite(level) or level <= 0 for level in levels):
                    raise UnsupportedInputError("historical discounts and FX must be positive and finite")
                observations[day] = levels
    if observations.keys() != {start, end}:
        raise UnsupportedInputError("selected window requires both exact archived closes")
    return observations[start], observations[end]


def _inventory(market):
    grid, = market.yield_curve_configurations
    if (grid.curve != "default" or not grid.tenors or grid.interpolation != "LogLinear"
            or grid.extrapolation != "FlatZero" or market.swap_indices or market.volatility_node_tenors):
        raise UnsupportedInputError("historical fixed slice requires a default LogLinear/FlatZero tenor grid")
    fx = []
    for record in market.recorded_data:
        if record.name == "FxRates":
            containers = record.children
            if (len(containers) != 1 or containers[0].name != "CurrencyPairs"
                    or any(row.name != "CurrencyPair" for row in containers[0].children)):
                raise UnsupportedInputError("unsupported historical FX inventory")
            fx.extend(row.text for row in containers[0].children)
        elif record.name in ("CreditStates", "AggregationScenarioDataCreditStates"):
            if tuple((row.name, row.text) for row in record.children) != (("NumberOfFactors", "0"),):
                raise UnsupportedInputError("historical credit state factors are unsupported")
        elif record.name not in {"BaseCurrency", "Currencies", "YieldCurves", "Indices"}:
            raise UnsupportedInputError(f"unrepresented historical factors in {record.name}")
    if any(len(pair) != 6 or pair[:3] == pair[3:] or pair[:3] not in market.currencies
           or pair[3:] not in market.currencies for pair in fx):
        raise UnsupportedInputError("historical FX requires an explicit oriented currency pair")
    keys = tuple(f"{kind}/{name}/{i}"
                 for kind, names in (("DiscountCurve", market.currencies), ("IndexCurve", market.indices))
                 for name in names for i in range(len(grid.tenors))) + tuple(f"FXSpot/{pair}/0" for pair in fx)
    if len(keys) != len(set(keys)):
        raise UnsupportedInputError("duplicate historical factor")
    return grid.tenors, keys


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def run_fixed_historical(historical_xml: Path, ordinary_xml: Path, *,
                         start: date, end: date, available_at: datetime, cutoff: datetime) -> dict:
    """Use the native absolute scenario grid at frozen as-of for supported holdings."""
    request = read_request(ordinary_xml, allow_single_fixed=True)
    code = request.context.base_currency
    asof = request.context.asof
    fixed_only = bool(request.portfolio) and all(
        is_local_fixed(trade, code) for trade in request.portfolio)
    if not fixed_only and (len(request.portfolio) != 2
                           or sum(is_local_fixed(trade, code) for trade in request.portfolio) != 1):
        raise UnsupportedInputError("historical slice requires local fixed legs or one fixed leg and one physical FX forward")
    historical_xml = Path(historical_xml)
    xml = ET.parse(historical_xml).getroot()
    setup = xml.find("Setup")
    analytic = xml.find("Analytics/Analytic[@type='historicalSimulationVar']")
    if (setup is None or analytic is None or _param(analytic, "active", "N") != "Y"
            or _date_ore(_param(setup, "asofDate"), "historical reference") != asof
            or _param(setup, "baseCurrency") != code
            or _param(analytic, "mporOverlappingPeriods") != "true"):
        raise UnsupportedInputError("historical source needs the exact target as-of and overlapping configuration")
    if any("adjustment" in node.get("name", "").lower() or "return" in node.get("name", "").lower()
           or "scaling" in node.get("name", "").lower()
           for node in (*setup, *analytic)):
        raise UnsupportedInputError("historical return overrides and adjustments are outside this slice")
    root = historical_xml.parent.parent if historical_xml.parent.name.lower() == "input" else historical_xml.parent
    folder = root / _param(setup, "inputPath")
    hashes = {}
    for role, path in request.source_files.items():
        if role == "portfolioFile":
            continue
        hashes[role] = _hash(folder / _param(setup, role))
        if _hash(path) != hashes[role]:
            raise UnsupportedInputError(f"ordinary market differs from historical raw {role}")
    roles = resolve_market_roles(xml, request.market_config_file)
    if request.market_configuration != "default" or roles["pricing"].requested_configuration != "default":
        raise UnsupportedInputError("historical slice requires the native default scenario-market role")

    first, last = (_date_ore(item, "historical period")
                   for item in _param(analytic, "historicalPeriod").split(","))
    calendar_name = _param(analytic, "mporCalendar")
    calendar = resolve_calendar(calendar_name)
    horizon = int(_param(analytic, "mporDays"))
    if calendar is None or horizon <= 0:
        raise UnsupportedInputError("historical slice requires a known calendar and positive horizon")
    _window(calendar, horizon, first, last, start, end, available_at, cutoff, asof)

    simulation_file = folder / _param(analytic, "simulationConfigFile")
    simulation = parse_simulation_xml(simulation_file)
    if simulation.market is None or simulation.parameters is not None or simulation.cross_asset_model is not None:
        raise UnsupportedInputError("historical slice requires a market-only scenario grid")
    tenors, keys = _inventory(simulation.market)
    archive = folder / _param(analytic, "historicalScenarioFile")
    before, after = _read_window(archive, keys, start, end)

    if not fixed_only:
        portfolio_hash = _hash(request.source_files["portfolioFile"])
        if portfolio_hash != _hash(folder / _param(setup, "portfolioFile")):
            raise UnsupportedInputError("historical FX requires identical ordinary and historical holdings")
        simulation_role = roles.get("simulation")
        discount_role = roles["pricing"].objects["DiscountingCurves"].values
        if (simulation.market.base_currency != code or simulation_role is None
                or simulation_role.objects["DiscountingCurves"].values != discount_role):
            raise UnsupportedInputError("historical FX requires consistent pricing and simulation discount roles")
        market = build_eur_usd_physical_market(request)
        if market is None:
            raise UnsupportedInputError("historical slice requires the supported EUR/USD physical forward market")
        result = replay_historical_fx(request, market, tenors, keys, before, after, discount_role)
        return dict(asof=str(asof), start=str(start), end=str(end), available_at=available_at.isoformat(),
                    cutoff=cutoff.isoformat(), currency=code, calendar=calendar_name, business_days=horizon,
                    overlap=True, historical_period=[str(first), str(last)], scaling=1., displacement=0.,
                    hashes={**hashes, "archive": _hash(archive), "simulation": _hash(simulation_file),
                            "historical_config": _hash(historical_xml), "held_portfolio": portfolio_hash},
                    **result)

    snapshot = load_market_snapshot(request)
    market = build_source_bound_market(request, snapshot)
    reference = roles["pricing"].objects["DiscountingCurves"].values.get(code)
    if not reference or market.provenance.get(f"discount:{code}", {}).get("object_reference") != reference:
        raise UnsupportedInputError("historical discount role differs from ordinary pricing")
    curve = market.discount_curves[code]
    origin = curve.referenceDate()
    if origin.to_date() != asof:
        raise UnsupportedInputError("target discount reference date differs from replay as-of")
    dates = (origin, *(origin + ql.Period(p.source) for p in tenors))
    selected = tuple(f"DiscountCurve/{code}/{i}" for i in range(len(tenors)))
    if any(key not in keys for key in selected):
        raise UnsupportedInputError("selected discount curve absent from historical inventory")
    base = tuple(curve.discount(d) for d in dates)
    positions = {key: i for i, key in enumerate(selected, 1)}
    target = list(base)
    factors = []
    for key, a, b in zip(keys, before, after, strict=True):
        rate = b / a
        is_fx = key.startswith("FXSpot/")
        move = rate - 1. if is_fx else log(rate)
        index = positions.get(key)
        level = None if index is None else base[index] * exp(move)
        if index is not None:
            target[index] = level
        factors.append(dict(key=key, start=a, end=b, return_type="relative" if is_fx else "log",
                            move=move, base=None if index is None else base[index], target=level,
                            use="discount" if index is not None else "not consumed by local fixed cashflows"))
    # Native historical VaR uses absolute nodes for both base and shocked marks.
    # A zero-rate reference shares the proven interpolator without keeping the
    # ordinary curve's off-grid shape in either scenario.
    unity = ql.FlatForward(origin, 0., curve.dayCounter())
    specs = compile_cashflow_specs(request, index_overrides=snapshot.index_overrides)
    live = tuple(row for row in specs if row.pay_date > asof)
    marks = []
    for levels in (base, target):
        view = TenorDiscountSpread(unity, dates, levels)
        replay_market = replace(market, discount_curves={code: view})
        flows = evaluate_cashflows(request, live, replay_market)
        marks.append(price(request.context, request.portfolio, flows, replay_market))
    baseline, shocked = marks
    return dict(asof=str(asof), start=str(start), end=str(end), available_at=available_at.isoformat(), cutoff=cutoff.isoformat(),
                currency=code, discount_reference=reference,
                calendar=calendar_name, business_days=horizon, overlap=True,
                historical_period=[str(first), str(last)], scaling=1., displacement=0.,
                curve_grid=[str(d.to_date()) for d in dates], grid_levels_base=base, grid_levels_target=target,
                factor_inventory=factors, hashes={**hashes, "archive":_hash(archive),
                    "simulation":_hash(simulation_file), "historical_config":_hash(historical_xml),
                    "held_portfolio":_hash(request.source_files["portfolioFile"])},
                trades={key: dict(base=value, shocked=shocked.npvs[key], pnl=shocked.npvs[key]-value)
                        for key, value in baseline.npvs.items()})
