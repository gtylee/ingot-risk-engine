"""Ordinary MarketRisk cap/floor reports on the selected pricing market."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_trade_input import _parse_portfolio
from ingot.adapters.risk_inputs.market_risk import audit_market_risk_entrypoint
from ingot.adapters.risk_inputs.market_risk_capfloor_volatility import _source_surface
from ingot.adapters.risk_inputs.market_risk_sensitivity_scope import resolve_market_risk_sensitivity_scope
from ingot.adapters.risk_inputs.market_risk_scope import _safe_input_file
from ingot.adapters.risk_inputs.ore_cross_currency_market import build_market_risk_cross_currency_market
from ingot.capfloor import CapFloorMarket, NormalOptionletSurface, price_capfloor
from ingot.conventions.daycounts import year_fraction
from ingot.domain import CapFloorTrade, RunRequest
from ingot.errors import UnsupportedInputError
from ingot.market import compile_capfloor_contracts
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.reports.ore_npv import OreNpvReportRow


@dataclass(frozen=True, slots=True)
class OrdinaryCapFloorReports:
    """Typed ordinary report rows and the selected source receipt."""

    trade_ids: tuple[str, ...]
    npv_rows: tuple[OreNpvReportRow, ...]
    cashflow_rows: tuple[OreCashflowReportRow, ...]
    source_sha256: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class _SelectedCapFloorSource:
    entrypoint: Path
    request: RunRequest
    sensitivity_file: Path


def price_market_risk_ordinary_capfloors(
    ore_xml: str | Path, *, trade_ids: tuple[str, ...] | None = None,
) -> OrdinaryCapFloorReports:
    """Price a cap/floor book or explicit subset on the ordinary pricing role.

    This route deliberately does not construct a simulation market or report
    sensitivity results. It is limited to vanilla cap/floor books whose
    selected pricing curves and original normal term-vol sources are supported.
    """
    entrypoint = Path(ore_xml).resolve()
    root = ET.parse(entrypoint).getroot()
    explicit_partition = trade_ids is not None
    request = read_request(entrypoint, analytic_scope=frozenset({"npv"}), trade_ids=(),
                           allow_empty_portfolio=True, allow_external_pricing_engines=True)
    portfolio_path = request.source_files["portfolioFile"]
    source_nodes = ET.parse(portfolio_path).getroot().findall("./Trade")
    source_ids = tuple(node.get("id", "").strip() for node in source_nodes)
    if not source_ids or any(not value for value in source_ids) or len(set(source_ids)) != len(source_ids):
        raise UnsupportedInputError("ordinary cap/floor route requires unique source trade IDs")
    trade_ids = source_ids if trade_ids is None else trade_ids
    if not trade_ids or len(trade_ids) != len(set(trade_ids)) or not set(trade_ids) <= set(source_ids):
        raise UnsupportedInputError("ordinary cap/floor partition differs from source trade IDs")
    if any((node.findtext("./TradeType") or "").strip() != "CapFloor"
           for node in source_nodes if node.get("id", "").strip() in trade_ids):
        raise UnsupportedInputError("ordinary cap/floor route requires a cap/floor-only scope")
    if explicit_partition:
        engine_path = request.source_files["pricingEnginesFile"]
        entries = ET.parse(engine_path).getroot().findall("./Product[@type='CapFloor']")
        if (len(entries) != 1 or entries[0].findtext("Model") != "IborCapModel"
                or entries[0].findtext("Engine") != "IborCapEngine"
                or entries[0].findall("./ModelParameters/*")
                or any(p.tag != "Parameter" or p.attrib != {"name": "SensitivityTemplate"}
                       or len(p) for p in entries[0].findall("./EngineParameters/*"))):
            raise UnsupportedInputError("unsupported selected ordinary cap/floor pricing engine")
    trades = _parse_portfolio(portfolio_path, trade_ids=trade_ids,
                              conventions_file=request.conventions_file)
    if not all(isinstance(trade, CapFloorTrade) for trade in trades):
        raise UnsupportedInputError("ordinary cap/floor source did not resolve to typed cap/floor trades")

    analytics = root.findall("./Analytics/Analytic")
    sensitivity_node = next((node for node in analytics
                             if node.get("type") == "sensitivity"
                             and (node.findtext("./Parameter[@name='active']") or "").strip().casefold()
                             in {"y", "true", "1"}), None)
    if sensitivity_node is None:
        raise UnsupportedInputError("ordinary cap/floor MarketRisk route requires the selected sensitivity config")
    controls = {node.get("name"): (node.text or "").strip()
                for node in sensitivity_node.findall("./Parameter")}
    sensitivity_file = _safe_input_file(
        request.input_dir, controls.get("sensitivityConfigFile", ""), "selected sensitivity config")
    simulation_file = _safe_input_file(
        request.input_dir, controls.get("marketConfigFile", ""), "selected sensitivity market")

    source_paths = {"ore_xml": entrypoint, **dict(request.source_files),
                    "sensitivity_file": sensitivity_file, "simulation_file": simulation_file}
    hashes_before = {name: sha256(path.read_bytes()).hexdigest()
                     for name, path in source_paths.items()}

    currencies = {request.context.base_currency, *(trade.currency for trade in trades)}
    indices = {trade.index for trade in trades}
    pairs = {frozenset((request.context.base_currency, trade.currency))
             for trade in trades if trade.currency != request.context.base_currency}
    selection = resolve_market_risk_sensitivity_scope(
        sensitivity_file, audit_market_risk_entrypoint(entrypoint), request,
        pairs, currencies, indices)
    # The empty request prevents the sensitivity/linear builder from consuming
    # the cap/floor portfolio. Its selected pricing role still builds the exact
    # discount, projection, fixing and FX handles used by ordinary pricing.
    raw = build_market_risk_cross_currency_market(
        entrypoint, request, selection.sensitivity.shifts, market_role="pricing")

    source_scope = _SelectedCapFloorSource(entrypoint, request, sensitivity_file)
    surfaces = {}
    for trade in trades:
        if trade.index in surfaces:
            continue
        _ref, _strip, keys, grid, _calendar, _convention, _index = _source_surface(
            source_scope, raw, trade.currency, trade.index)
        for role_key in (f"discount:{trade.currency}", f"forward:{trade.index}"):
            receipt = raw.market.provenance.get(role_key)
            if receipt is None or receipt.get("market_role") != "pricing":
                raise UnsupportedInputError(
                    f"ordinary cap/floor {role_key} is not bound to selected pricing market")
        dates = tuple(day.to_date() for day in grid.fixing_dates)
        strikes = tuple(float(value) for value in grid.strikes)
        # Keep the full source quote set as calibration lineage. This adapter
        # has no fixing-by-fixing quote mapping, so it deliberately emits no
        # indicative quote labels for the stripped nodes.
        quote_rows = (("",) * len(strikes),) * len(dates)
        surface = NormalOptionletSurface(
            trade.index, dates, tuple(grid.fixing_times), (strikes,) * len(dates),
            tuple(tuple(float(v) for v in row) for row in grid.vols), quote_rows,
            (), (), ";".join(keys), grid, grid.day_counter.name(),
            allow_extrapolation=True, calibration_quote_ids=keys)
        surfaces[trade.index] = surface

    contracts = compile_capfloor_contracts(
        request.context, trades, index_overrides=raw.market.index_overrides)
    cap_market = CapFloorMarket(surfaces, {name: surface.provenance
                                          for name, surface in surfaces.items()})
    npv_rows, cashflow_rows = [], []
    contract_by_id = {contract.trade_id: contract for contract in contracts}
    for trade in sorted(trades, key=lambda row: row.trade_id):
        contract = contract_by_id[trade.trade_id]
        value = price_capfloor(request.context, contract, raw.market, cap_market,
                               source_coupon_mode=True, exclude_settled=True)
        if not value.optionlets:
            raise UnsupportedInputError(
                f"ordinary cap/floor {trade.trade_id} has no remaining payable optionlets")
        maturity = max(row.pay_date for row in contract.optionlets)
        npv_rows.append(OreNpvReportRow(
            trade.trade_id, "CapFloor", maturity,
            _maturity_time(request.context.asof, maturity), value.npv_local, trade.currency,
            value.npv_base, request.context.base_currency, trade.notional, trade.currency,
            trade.notional * value.fx_to_base, trade.netting_set, trade.counterparty))
        for row in value.optionlets:
            coupon = row.option_rate
            accrued = row.accrued_amount
            if row.coupon_start < request.context.asof < row.coupon_end:
                accrued = row.position * row.notional * coupon * year_fraction(
                    trade.coupon_day_count, row.coupon_start, request.context.asof)
            projected = row.fixing_date > request.context.asof
            cashflow_rows.append(OreCashflowReportRow(
                trade.trade_id, "CapFloor", row.optionlet_no, 0, row.pay_date,
                "InterestProjected" if projected else "Interest", row.amount,
                trade.currency, coupon, row.coupon_accrual, row.coupon_start,
                row.coupon_end, accrued, row.fixing_date, row.fixing_value,
                row.position * row.notional, row.discount_factor, row.present_value,
                value.fx_to_base, row.present_value * value.fx_to_base,
                request.context.base_currency,
                floor_strike=row.strike if trade.option_type == "floor" else None,
                cap_strike=row.strike if trade.option_type == "cap" else None,
                floor_volatility=row.volatility if projected and trade.option_type == "floor" else None,
                cap_volatility=row.volatility if projected and trade.option_type == "cap" else None,
                effective_floor_volatility=(row.effective_volatility
                    if projected and trade.option_type == "floor" else None),
                effective_cap_volatility=(row.effective_volatility
                    if projected and trade.option_type == "cap" else None)))

    hashes_after = {name: sha256(path.read_bytes()).hexdigest()
                    for name, path in source_paths.items()}
    if hashes_before != hashes_after:
        raise UnsupportedInputError("ordinary cap/floor source inputs changed during pricing")
    hashes = tuple(sorted(hashes_after.items()))
    return OrdinaryCapFloorReports(trade_ids, tuple(npv_rows), tuple(cashflow_rows), hashes)
