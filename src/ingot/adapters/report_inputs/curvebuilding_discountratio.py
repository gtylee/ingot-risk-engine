"""Source-bound acceptance inputs for supported raw DiscountRatio cases.

This adapter assembles bounded source builders, selected FX-forward pricing,
and market-calibration values from raw inputs. It does not write files.
"""
from __future__ import annotations

from datetime import date
from math import isclose, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.curvebuilding_raw_secondary_config import read_quotes
from ingot.adapters.ore_fx_conventions import (
    resolve_fx_spot_convention,
    resolve_fx_trade_settlements,
    resolve_fx_value_date,
)
from ingot.adapters.ore_input import _parse_portfolio
from ingot.adapters.ore_market_selection import MarketSelectionError, resolve_pricing_configuration
from ingot.adapters.report_inputs.curvebuilding_contracts import ORE_SOURCE_COMMIT
from ingot.adapters.report_inputs.curvebuilding_discountratio_calibration import (
    _rate_helper_cashflows,
    _resettable_helper_cashflows,
)
from ingot.adapters.report_inputs.curvebuilding_source_contracts import _selected_columns
from ingot.adapters.report_inputs.curvebuilding_discountratio_curves import (
    _ql_date,
    _yield_reference,
    build_discount_ratio_curve_inputs,
)
from ingot.adapters.report_inputs.curvebuilding_discountratio_contracts import (
    CurveBuildingDiscountRatioExample,
    FXForwardSettlementCashflow,
    UnsupportedDiscountRatioExample,
)
from ingot.ore_definitions.curves import CurvesRequest
from ingot.domain import EvaluatedFXForward, FXForward, PricingResult, ValuationContext
from ingot.market_types import BuiltMarket
from ingot.pricing import price
from ingot.reports.ore_csv import _render_npv
from ingot.reports.ore_csv_schema import FLOW_COLUMNS, NA, _csv


def _render_fx_cashflow_report(
    pricing_result: PricingResult,
    flows: tuple[FXForwardSettlementCashflow, ...],
) -> str:
    """Render the source's two physical Notional legs for each FX forward."""
    trade_order = {trade.trade_id: index for index, trade in enumerate(pricing_result.trades)}
    rows = []
    for flow in sorted(flows, key=lambda item: (trade_order[item.trade_id], item.leg_no)):
        rows.append({
            "#TradeId": flow.trade_id,
            "Type": "FxForward",
            "CashflowNo": flow.cashflow_no,
            "LegNo": flow.leg_no,
            "PayDate": flow.pay_date.isoformat(),
            "FlowType": "Notional",
            "Amount": format(flow.amount, ".4f"),
            "Currency": flow.currency,
            "Coupon": NA,
            "Accrual": NA,
            "AccrualStartDate": NA,
            "AccrualEndDate": NA,
            "AccruedAmount": NA,
            "fixingDate": NA,
            "fixingValue": NA,
            "Notional": NA,
            "DiscountFactor": format(flow.discount_factor, ".10f"),
            "PresentValue": format(flow.present_value, ".10f"),
            "FXRate(Local-Base)": format(flow.fx_rate_local_base, ".10f"),
            "PresentValue(Base)": format(flow.present_value_base, ".10f"),
            "BaseCurrency": pricing_result.context.base_currency,
            "FloorStrike": NA,
            "CapStrike": NA,
            "FloorVolatility": NA,
            "CapVolatility": NA,
            "EffectiveFloorVolatility": NA,
            "EffectiveCapVolatility": NA,
        })
    if len(rows) != 2 * len(pricing_result.trades):
        raise UnsupportedDiscountRatioExample("each supported physical FX forward needs two settlement legs")
    return _csv(FLOW_COLUMNS, rows)
def _raw_source(input_dir: Path, shared_input: Path, setup: ET.Element,
                key: str) -> tuple[Path, bytes]:
    configured = _parameter(setup, key)
    lexical = Path(configured)
    candidate = lexical if lexical.is_absolute() else input_dir / lexical
    if candidate.is_symlink() or not candidate.is_file():
        raise UnsupportedDiscountRatioExample(f"declared raw {key} must be a regular file")
    path = candidate.resolve()
    roots = (input_dir.resolve(), shared_input.resolve())
    if not any(path.is_relative_to(root) for root in roots):
        raise UnsupportedDiscountRatioExample(f"declared raw {key} escapes the original input roots")
    return path, path.read_bytes()


def _required_parameter(node: ET.Element, name: str) -> str:
    values = node.findall(f"./Parameter[@name='{name}']")
    if len(values) != 1 or not (values[0].text or "").strip():
        raise UnsupportedDiscountRatioExample(f"original {name} parameter is missing or ambiguous")
    return (values[0].text or "").strip()


def _parameter(node: ET.Element, name: str) -> str:
    return _required_parameter(node, name)


def _analytics(root: ET.Element) -> dict[str, dict[str, str]]:
    active: dict[str, dict[str, str]] = {}
    for analytic in root.findall("./Analytics/Analytic"):
        kind = analytic.get("type", "").strip()
        values: dict[str, str] = {}
        for node in analytic.findall("./Parameter"):
            name = node.get("name", "").strip()
            if not name or name in values:
                raise UnsupportedDiscountRatioExample("analytic has an empty or duplicate parameter")
            values[name] = (node.text or "").strip()
        enabled = values.get("active", "N").upper()
        if enabled not in {"Y", "N"}:
            raise UnsupportedDiscountRatioExample(f"analytic {kind!r} has an invalid active flag")
        if enabled == "Y":
            if not kind or kind in active:
                raise UnsupportedDiscountRatioExample("active analytic types must be unique")
            active[kind] = values
    unsupported = set(active) - {"npv", "cashflow", "curves"}
    if unsupported:
        raise UnsupportedDiscountRatioExample(
            f"active analytics are outside this adapter: {sorted(unsupported)}"
        )
    if set(active) != {"npv", "cashflow", "curves"}:
        raise UnsupportedDiscountRatioExample("active NPV, cashflow, and curves analytics are required")
    return active


def _output_name(analytic: dict[str, str], analytic_type: str) -> str:
    value = analytic.get("outputFileName", "").strip()
    if not value or Path(value).name != value or value in {".", ".."}:
        raise UnsupportedDiscountRatioExample(
            f"active {analytic_type} analytic needs a local outputFileName"
        )
    return value


def build_curvebuilding_discountratio_example(
    ore_xml_path: str | Path,
) -> CurveBuildingDiscountRatioExample:
    """Build supported raw curve, pricing, and calibration requests.

    Eligibility comes from parsed analytics, curve recipes, market roles, and
    the selected FX-forward engine. Source hashes are provenance only.
    """
    entrypoint = Path(ore_xml_path)
    if entrypoint.is_symlink() or not entrypoint.is_file():
        raise UnsupportedDiscountRatioExample("ORE entrypoint must be a regular raw XML file")
    ore_bytes = entrypoint.read_bytes()
    try:
        root = ET.fromstring(ore_bytes)
    except ET.ParseError as exc:
        raise UnsupportedDiscountRatioExample("ORE entrypoint is invalid XML") from exc
    if root.tag != "ORE":
        raise UnsupportedDiscountRatioExample("an ORE root is required")
    setup = root.find("./Setup")
    if setup is None:
        raise UnsupportedDiscountRatioExample("ORE Setup is missing")
    input_dir = entrypoint.parent.resolve()
    shared_input = entrypoint.parent.parent.parent / "Input"
    keys = (
        "curveConfigFile", "conventionsFile", "marketDataFile", "marketConfigFile",
        "fixingDataFile", "pricingEnginesFile", "portfolioFile",
    )
    resolved = {key: _raw_source(input_dir, shared_input, setup, key) for key in keys}
    paths = {key: value[0] for key, value in resolved.items()}
    raw_files = {key: value[1] for key, value in resolved.items()}
    try:
        asof = date.fromisoformat(_required_parameter(setup, "asofDate"))
    except ValueError as exc:
        raise UnsupportedDiscountRatioExample("Setup asofDate must be an ISO calendar date") from exc

    active = _analytics(root)
    npv_base = active["npv"].get("baseCurrency", "").strip().upper()
    if len(npv_base) != 3 or not npv_base.isalpha():
        raise UnsupportedDiscountRatioExample("active NPV analytic needs a three-letter baseCurrency")
    output_names = (
        ("npv", _output_name(active["npv"], "npv")),
        ("cashflow", _output_name(active["cashflow"], "cashflow")),
        ("curves", _output_name(active["curves"], "curves")),
    )
    if len({value for _, value in output_names}) != len(output_names):
        raise UnsupportedDiscountRatioExample("active analytic output names must be distinct")
    try:
        request = CurvesRequest.from_ore_xml(ore_bytes)
    except ValueError as exc:
        raise UnsupportedDiscountRatioExample(f"curves analytic is unsupported: {exc}") from exc

    selectors = root.findall("./Markets/Parameter[@name='pricing']")
    if len(selectors) != 1 or not (selectors[0].text or "").strip():
        raise UnsupportedDiscountRatioExample("Markets pricing selector is missing or ambiguous")
    pricing_selector = (selectors[0].text or "").strip()
    try:
        pricing_market = resolve_pricing_configuration(paths["marketConfigFile"], pricing_selector)
        curve_market, selected_columns = _selected_columns(
            paths["marketConfigFile"], raw_files["marketConfigFile"], request.configuration
        )
    except (MarketSelectionError, ValueError) as exc:
        raise UnsupportedDiscountRatioExample(f"selected raw market roles are unsupported: {exc}") from exc

    try:
        engine_root = ET.fromstring(raw_files["pricingEnginesFile"])
    except ET.ParseError as exc:
        raise UnsupportedDiscountRatioExample("pricing engine file is invalid XML") from exc
    fx_engines = engine_root.findall("./Product[@type='FxForward']")
    if (engine_root.tag != "PricingEngines" or len(fx_engines) != 1
            or (fx_engines[0].findtext("./Model") or "").strip() != "DiscountedCashflows"
            or (fx_engines[0].findtext("./Engine") or "").strip() != "DiscountingFxForwardEngine"):
        raise UnsupportedDiscountRatioExample(
            "selected FxForward engine must be DiscountedCashflows/DiscountingFxForwardEngine"
        )
    trades = _parse_portfolio(paths["portfolioFile"])
    if (not trades or any(not isinstance(trade, FXForward) for trade in trades)
            or len({trade.trade_id for trade in trades}) != len(trades)):
        raise UnsupportedDiscountRatioExample(
            "supported portfolio must contain uniquely identified FX forwards"
        )

    curve_inputs = build_discount_ratio_curve_inputs(
        entrypoint_name=entrypoint.name,
        ore_bytes=ore_bytes,
        asof=asof,
        request=request,
        paths=paths,
        raw_files=raw_files,
        selected_market_configuration=curve_market.selected_configuration,
        selected_columns=selected_columns,
    )
    coverage = curve_inputs.coverage
    curves = dict(curve_inputs.curves)
    calibrations = curve_inputs.calibrations
    calibration_report = curve_inputs.calibration_report
    helper_counts = curve_inputs.helper_count_by_curve
    max_error = curve_inputs.max_abs_helper_residual
    source_hashes = dict(coverage.source_hashes)

    settlements = resolve_fx_trade_settlements(paths["conventionsFile"], trades)
    discount_roles = pricing_market.objects["DiscountingCurves"].values
    discounts: dict[str, object] = {}
    for currency, reference in discount_roles.items():
        role_currency, curve_id = _yield_reference(reference, label=f"discount role {currency}")
        if role_currency != currency or curve_id not in curves:
            raise UnsupportedDiscountRatioExample(
                f"selected discount role {currency} is not bound to a supported source curve"
            )
        discounts[currency] = curves[curve_id]
    if npv_base not in discounts:
        raise UnsupportedDiscountRatioExample(
            f"selected market has no discount curve for NPV base currency {npv_base}"
        )

    needed_pairs = {
        frozenset((trade.bought_currency, trade.sold_currency)) for trade in trades
    }
    needed_pairs.update(
        frozenset((npv_base, currency))
        for trade in trades for currency in (trade.bought_currency, trade.sold_currency)
        if currency != npv_base
    )
    fx_roles = pricing_market.objects["FxSpots"].values
    selected_spot_sources: dict[frozenset[str], tuple[str, str, str]] = {}
    for reference in fx_roles.values():
        parts = reference.split("/")
        if len(parts) != 3 or parts[0] != "FX" or not parts[1] or not parts[2]:
            continue
        source, target = parts[1].upper(), parts[2].upper()
        pair = frozenset((source, target))
        if pair in needed_pairs:
            if pair in selected_spot_sources:
                raise UnsupportedDiscountRatioExample("selected market has ambiguous FX spot sources")
            selected_spot_sources[pair] = (source, target, f"FX/RATE/{source}/{target}")
    if set(selected_spot_sources) != needed_pairs:
        missing = sorted("/".join(sorted(pair)) for pair in needed_pairs - set(selected_spot_sources))
        raise UnsupportedDiscountRatioExample(f"selected market lacks direct raw FX spots for {missing}")
    raw_spots = read_quotes(
        raw_files["marketDataFile"],
        {value[2] for value in selected_spot_sources.values()},
        asof,
    )
    spot_role: dict[tuple[str, str], float] = {}
    for source, target, quote_key in selected_spot_sources.values():
        convention = resolve_fx_spot_convention(paths["conventionsFile"], (source, target))
        spot_date = resolve_fx_value_date(asof, convention)
        try:
            spot = (
                raw_spots[quote_key]
                * discounts[target].discount(_ql_date(spot_date))
                / discounts[source].discount(_ql_date(spot_date))
            )
        except KeyError as exc:
            raise UnsupportedDiscountRatioExample(
                f"FX spot {quote_key} lacks selected source/target discount curves"
            ) from exc
        if not isfinite(spot) or spot <= 0:
            raise UnsupportedDiscountRatioExample(
                f"raw FX spot {quote_key} could not be rolled back to as-of"
            )
        spot_role[(source, target)] = float(spot)

    def to_base(currency: str) -> float:
        if currency == npv_base:
            return 1.0
        if (npv_base, currency) in spot_role:
            return 1.0 / spot_role[(npv_base, currency)]
        if (currency, npv_base) in spot_role:
            return spot_role[(currency, npv_base)]
        raise UnsupportedDiscountRatioExample(
            f"selected market has no direct FX conversion from {currency} to {npv_base}"
        )

    fx_to_base = {
        currency: to_base(currency)
        for currency in {value for trade in trades
                         for value in (trade.bought_currency, trade.sold_currency)}
    }
    evaluated: list[EvaluatedFXForward] = []
    settlement_rows: list[FXForwardSettlementCashflow] = []
    for trade in trades:
        if trade.bought_currency not in discounts or trade.sold_currency not in discounts:
            raise UnsupportedDiscountRatioExample(
                f"FX forward {trade.trade_id} lacks selected discount curves for both currencies"
            )
        pay_date = settlements[trade.trade_id]
        if pay_date < asof:
            raise UnsupportedDiscountRatioExample(f"FX forward {trade.trade_id} is already settled")
        pay_qdate = _ql_date(pay_date)
        bought_df = float(discounts[trade.bought_currency].discount(pay_qdate))
        sold_df = float(discounts[trade.sold_currency].discount(pay_qdate))
        spot_bought_sold = spot_role.get((trade.bought_currency, trade.sold_currency))
        if spot_bought_sold is None:
            reverse_spot = spot_role.get((trade.sold_currency, trade.bought_currency))
            spot_bought_sold = 1.0 / reverse_spot if reverse_spot is not None else None
        if spot_bought_sold is None:
            raise UnsupportedDiscountRatioExample(
                f"FX forward {trade.trade_id} lacks a selected bought/sold spot binding"
            )
        # FxForward::build orders nominal1 as bought and nominal2 as sold.
        fair_forward = spot_bought_sold * sold_df / bought_df
        if not isfinite(fair_forward) or fair_forward <= 0:
            raise UnsupportedDiscountRatioExample(f"FX forward {trade.trade_id} has an invalid fair rate")
        if trade.bought_amount > trade.sold_amount * fair_forward:
            notional, notional_currency = trade.bought_amount, trade.bought_currency
        else:
            notional, notional_currency = trade.sold_amount, trade.sold_currency
        evaluated.append(EvaluatedFXForward(
            trade.trade_id, bought_df, sold_df,
            fx_to_base[trade.bought_currency], fx_to_base[trade.sold_currency],
            trade.sold_currency, notional_currency, notional, pay_date,
        ))
        for leg_no, (currency, amount) in enumerate((
            (trade.bought_currency, trade.bought_amount),
            (trade.sold_currency, -trade.sold_amount),
        )):
            discount_factor = float(discounts[currency].discount(pay_qdate))
            pv = amount * discount_factor
            settlement_rows.append(FXForwardSettlementCashflow(
                trade.trade_id, 1, leg_no, pay_date, amount, currency,
                discount_factor, fx_to_base[currency], pv, pv * fx_to_base[currency],
            ))

    provenance = {
        f"discount:{currency}": {
            "curve_id": reference.rsplit("/", 1)[-1],
            "source_sha256": dict(coverage.source_hashes),
        }
        for currency, reference in discount_roles.items()
    }
    built_market = BuiltMarket(
        asof, npv_base, discounts, {}, spot_role, {}, provenance,
    )
    pricing_result = price(ValuationContext(asof, npv_base), trades, tuple(evaluated), built_market)
    for trade in trades:
        pv_base = sum(
            flow.present_value_base for flow in settlement_rows if flow.trade_id == trade.trade_id
        )
        if not isclose(
            pv_base, pricing_result.npvs[trade.trade_id], rel_tol=1e-12, abs_tol=1e-7
        ):
            raise UnsupportedDiscountRatioExample(
                f"signed settlement legs do not sum to NPV for {trade.trade_id}"
            )
    settlement_cashflows = tuple(settlement_rows)
    npv_report = _render_npv(pricing_result)
    cashflow_report = _render_fx_cashflow_report(pricing_result, settlement_cashflows)
    computed_helper_cashflows = (
        _resettable_helper_cashflows(curve_inputs.helper_cashflows, asof=asof)
        + _rate_helper_cashflows(curve_inputs.rate_helper_cashflows)
    )
    computed_ledger_count = (
        len(curve_inputs.helper_cashflows) + len(curve_inputs.rate_helper_cashflows)
    )
    computed_row_count = len(computed_helper_cashflows)
    missing_helper_count = sum(count for _, count in helper_counts) - computed_ledger_count
    unsupported_outputs = (
        ((
            "todaysmarketcalibration_cashflows.csv is incomplete: computed "
            f"{computed_ledger_count} RateHelper ledgers ({computed_row_count} rows), "
            f"including {len(curve_inputs.helper_cashflows)} resettable cross-currency "
            f"and {len(curve_inputs.rate_helper_cashflows)} ordinary single-currency ledgers; "
            f"{missing_helper_count} selected RateHelper ledgers still lack typed "
            "cashflow diagnostics"
        ),)
        if request.output_todays_market_calibration else ()
    )
    return CurveBuildingDiscountRatioExample(
        ORE_SOURCE_COMMIT, coverage, pricing_result, settlement_cashflows,
        npv_report, cashflow_report, calibrations, calibration_report,
        None, output_names, tuple(sorted(source_hashes.items())), helper_counts,
        tuple((source, target, value) for (source, target), value in sorted(spot_role.items())),
        max_error, unsupported_outputs, computed_helper_cashflows,
    )

__all__ = [
    "FXForwardSettlementCashflow",
    "CurveBuildingDiscountRatioExample",
    "UnsupportedDiscountRatioExample",
    "build_curvebuilding_discountratio_example",
]
