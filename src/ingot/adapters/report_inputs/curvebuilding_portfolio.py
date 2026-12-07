"""Source-configured deterministic ORE portfolio pricing."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw_secondary_config import read_quotes
from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.adapters.ore_trade_input import (
    _use_at_par_coupons_curves, _use_at_par_coupons_trades,
)
from ingot.adapters.ore_xml import _date_ore
from ingot.adapters.report_inputs.curvebuilding_candidates import _verified_candidates
from ingot.adapters.report_inputs.curvebuilding_fra_pricing import price_fra
from ingot.adapters.report_inputs.curvebuilding_swap_pricing import price_source_swap
from ingot.adapters.report_inputs.curvebuilding_source_contracts import (
    _curve_nodes, _selected_columns,
)
from ingot.adapters.report_inputs.curvebuilding_portfolio_types import (
    DEFERRED_SWAP,
    DUPLICATE_ID,
    PRICED,
    UNSUPPORTED_PRODUCT,
    CurveBuildingFraValuation,
    CurveBuildingPortfolioError,
    CurveBuildingPortfolioResult,
    CurveBuildingSwapValuation,
    CurveBuildingTradeStatus,
)
from ingot.reports.ore_npv import (
    OreNpvNumberFormat, render_ore_npv_report,
)

def _parameters(node: ET.Element, label: str) -> dict[str, str]:
    if any(child.tag != "Parameter" for child in node):
        raise CurveBuildingPortfolioError(f"{label} contains unsupported fields")
    result: dict[str, str] = {}
    for child in node.findall("./Parameter"):
        name, value = child.get("name", "").strip(), (child.text or "").strip()
        if not name or name in result:
            raise CurveBuildingPortfolioError(f"{label} has an empty or duplicate parameter")
        result[name] = value
    return result


def _regular(path: Path, label: str) -> tuple[Path, bytes]:
    if path.is_symlink() or not path.is_file():
        raise CurveBuildingPortfolioError(f"{label} must be a regular raw input file")
    resolved = path.resolve()
    return resolved, resolved.read_bytes()


def _configured_path(root: Path, configured: str, label: str) -> Path:
    raw = Path(configured)
    path = raw if raw.is_absolute() else root / raw
    if path.is_symlink():
        raise CurveBuildingPortfolioError(f"{label} must not be a symlink")
    return path.resolve()


def _date(value: str, label: str) -> date:
    try:
        return _date_ore(value, label)
    except ValueError as exc:
        raise CurveBuildingPortfolioError(str(exc)) from exc


def _fx_rates_to_base(
    currencies: set[str], base: str, role, market_data: bytes, asof: date,
) -> dict[str, float]:
    references: dict[tuple[str, str], str] = {}
    for pair, reference in role.objects["FxSpots"].values.items():
        parts = reference.split("/")
        if (len(pair) != 6 or not pair.isalpha() or len(parts) != 3
                or parts[0] != "FX" or pair != parts[1] + parts[2]):
            raise CurveBuildingPortfolioError(f"invalid selected FX spot reference {reference!r}")
        references[(parts[1], parts[2])] = reference
    needed_pairs: set[tuple[str, str]] = set()
    for currency in currencies - {base}:
        pairs = {(base, currency), (currency, base)} & set(references)
        if not pairs:
            raise CurveBuildingPortfolioError(
                f"selected pricing market has no FX spot to {base} for {currency}"
            )
        if len(pairs) != 1:
            raise CurveBuildingPortfolioError(
                f"selected pricing market has ambiguous direct and inverse FX spots for {currency}/{base}"
            )
        needed_pairs.update(pairs)
    quote_ids = {f"FX/RATE/{left}/{right}" for left, right in needed_pairs}
    try:
        quotes = read_quotes(market_data, quote_ids, asof) if quote_ids else {}
    except (ValueError, KeyError) as exc:
        raise CurveBuildingPortfolioError(f"selected raw FX quote is unavailable: {exc}") from exc
    result = {base: 1.0}
    for currency in currencies - {base}:
        pair = (base, currency) if (base, currency) in needed_pairs else (currency, base)
        value = float(quotes[f"FX/RATE/{pair[0]}/{pair[1]}"])
        if not isfinite(value) or value <= 0:
            raise CurveBuildingPortfolioError(
                f"selected FX quote FX/RATE/{pair[0]}/{pair[1]} must be positive"
            )
        result[currency] = 1.0 / value if pair[0] == base else value
    return result


def price_curvebuilding_portfolio(
    ore_xml_path: str | Path,
) -> CurveBuildingPortfolioResult:
    """Price supported raw swaps and FRAs; return an excerpt, never active reports."""
    entrypoint, ore_bytes = _regular(Path(ore_xml_path), "ORE entrypoint")
    try:
        root = ET.fromstring(ore_bytes)
    except ET.ParseError as exc:
        raise CurveBuildingPortfolioError("invalid ORE entrypoint XML") from exc
    if root.tag != "ORE":
        raise CurveBuildingPortfolioError("ORE root is required")
    setup_nodes = root.findall("./Setup")
    if len(setup_nodes) != 1:
        raise CurveBuildingPortfolioError("one ORE Setup block is required")
    setup = _parameters(setup_nodes[0], "ORE Setup")
    required = (
        "asofDate", "portfolioFile", "curveConfigFile", "conventionsFile",
        "marketDataFile", "marketConfigFile", "fixingDataFile", "pricingEnginesFile",
    )
    if any(not setup.get(name) for name in required):
        missing = next(name for name in required if not setup.get(name))
        raise CurveBuildingPortfolioError(f"ORE Setup {missing} is missing")
    asof = _date(setup["asofDate"], "as-of")
    case_root = entrypoint.parent.parent if entrypoint.parent.name.casefold() == "input" else entrypoint.parent
    input_dir = _configured_path(case_root, setup.get("inputPath", "Input"), "inputPath")
    paths: dict[str, Path] = {"ore.xml": entrypoint}
    sources: dict[str, bytes] = {"ore.xml": ore_bytes}
    for name in required[1:]:
        paths[name], sources[name] = _regular(
            _configured_path(input_dir, setup[name], name), name,
        )
    try:
        portfolio = ET.fromstring(sources["portfolioFile"])
        engine_root = ET.fromstring(sources["pricingEnginesFile"])
    except ET.ParseError as exc:
        raise CurveBuildingPortfolioError("invalid raw portfolio or pricing-engine XML") from exc
    if portfolio.tag != "Portfolio" or engine_root.tag != "PricingEngines":
        raise CurveBuildingPortfolioError("Portfolio and PricingEngines roots are required")
    trades = portfolio.findall("./Trade")
    if not trades:
        raise CurveBuildingPortfolioError("ORE portfolio contains no Trade elements")

    analytics_node = root.find("./Analytics")
    if analytics_node is None:
        raise CurveBuildingPortfolioError("ORE Analytics is missing")
    active: dict[str, dict[str, str]] = {}
    active_outputs: dict[str, str] = {}
    for node in analytics_node.findall("./Analytic"):
        kind = (node.get("type") or "").strip()
        params = _parameters(node, f"ORE {kind} analytic")
        flag = params.get("active", "N").upper()
        if flag not in {"Y", "N"}:
            raise CurveBuildingPortfolioError(f"ORE {kind} active flag must be Y or N")
        if flag == "Y":
            if not kind or kind in active:
                raise CurveBuildingPortfolioError("active ORE analytics have empty or duplicate types")
            filename = params.get("outputFileName", "")
            if not filename or Path(filename).is_absolute() or ".." in Path(filename).parts:
                raise CurveBuildingPortfolioError(
                    f"active {kind} outputFileName is missing or unsafe"
                )
            active[kind] = params
            active_outputs[kind] = filename
    if "npv" not in active:
        raise CurveBuildingPortfolioError("active ORE NPV analytic is required")
    base = active["npv"].get("baseCurrency", "").upper()
    if len(base) != 3 or not base.isascii() or not base.isalpha():
        raise CurveBuildingPortfolioError("active NPV baseCurrency must be explicit")

    swap_engines = engine_root.findall("./Product[@type='Swap']")
    if (len(swap_engines) != 1
            or (swap_engines[0].findtext("./Model") or "").strip() != "DiscountedCashflows"
            or (swap_engines[0].findtext("./Engine") or "").strip() != "DiscountingSwapEngine"
            or any(swap_engines[0].find(f"./{name}") is not None
                   and (list(swap_engines[0].find(f"./{name}"))
                        or (swap_engines[0].findtext(f"./{name}") or "").strip())
                   for name in ("ModelParameters", "EngineParameters"))):
        raise CurveBuildingPortfolioError(
            "deterministic portfolio pricing requires the configured DiscountingSwapEngine"
        )
    markets = root.find("./Markets")
    if markets is None:
        raise CurveBuildingPortfolioError("ORE Markets is missing")
    market_params = _parameters(markets, "ORE Markets")
    pricing = market_params.get("pricing", "")
    if not pricing:
        raise CurveBuildingPortfolioError("ORE Markets pricing selector is required")
    role, selected = _selected_columns(
        paths["marketConfigFile"], sources["marketConfigFile"], pricing,
    )
    builder_path, builder_bytes = _regular(
        paths["marketDataFile"].parent / "curveconfig.xml", "shared curveconfig.xml",
    )
    candidate_curves, _candidate_blockers, extra_hashes, _ = _verified_candidates(
        selected,
        _curve_nodes(sources["curveConfigFile"]),
        _curve_nodes(builder_bytes),
        builder_path,
        paths["conventionsFile"],
        paths["marketDataFile"],
        paths["marketConfigFile"],
        role,
        asof,
        paths["curveConfigFile"],
        paths["fixingDataFile"],
    )
    fixing_text = sources["fixingDataFile"].decode("utf-8")
    fixings = parse_global_fixings(fixing_text)
    currencies = {
        (trade.findtext("./ForwardRateAgreementData/Currency") or "").strip().upper()
        for trade in trades
        if (trade.findtext("./TradeType") or "").strip() == "ForwardRateAgreement"
    }
    currencies.discard("")
    fx_rates = _fx_rates_to_base(
        currencies, base, role, sources["marketDataFile"], asof,
    )
    if setup.get("implyTodaysFixings", "N").upper() not in {"N", "NO", "FALSE", "0"}:
        raise CurveBuildingPortfolioError(
            "implyTodaysFixings=Y is unsupported by the deterministic pricing slice"
        )
    try:
        use_at_par_curves = _use_at_par_coupons_curves(setup_nodes[0])
        use_at_par_trades = _use_at_par_coupons_trades(setup_nodes[0])
    except ValueError as exc:
        raise CurveBuildingPortfolioError(f"unsupported ORE coupon policy: {exc}") from exc
    source_identity = sha256(b"".join(
        sha256(sources[name]).digest() for name in sorted(sources)
    ) + sha256(builder_bytes).digest()).hexdigest()

    previous_date = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = ql.Date.from_date(asof)
    first_ids: dict[str, int] = {}
    statuses: list[CurveBuildingTradeStatus] = []
    fra_valuations: list[CurveBuildingFraValuation] = []
    swap_valuations: list[CurveBuildingSwapValuation] = []
    curve_inputs = {}
    fx_rates_by_currency = dict(fx_rates)
    try:
        for ordinal, trade in enumerate(trades, 1):
            trade_id = (trade.get("id") or "").strip()
            trade_type = (trade.findtext("./TradeType") or "").strip()
            if not trade_id or not trade_type:
                raise CurveBuildingPortfolioError(
                    f"Portfolio/Trade row {ordinal} needs an id and TradeType"
                )
            if trade_id in first_ids:
                statuses.append(CurveBuildingTradeStatus(
                    ordinal, trade_id, trade_type, DUPLICATE_ID,
                    "ORE Portfolio::add rejects later rows with an already reserved ID",
                    first_ids[trade_id],
                ))
                continue
            first_ids[trade_id] = ordinal
            if trade_type == "ForwardRateAgreement":
                try:
                    value = price_fra(
                        trade, asof=asof, base_currency=base, role=role,
                        curves=candidate_curves, fixings=fixings, fx_rates=fx_rates,
                    )
                except (CurveBuildingPortfolioError, KeyError, RuntimeError, ValueError) as exc:
                    statuses.append(CurveBuildingTradeStatus(
                        ordinal, trade_id, trade_type, UNSUPPORTED_PRODUCT, str(exc),
                    ))
                else:
                    fra_valuations.append(value)
                    statuses.append(CurveBuildingTradeStatus(
                        ordinal, trade_id, trade_type, PRICED,
                        "selected index, discount, and FX market objects were applied",
                    ))
            elif trade_type == "Swap":
                try:
                    def fx_rate_for_currency(currency: str) -> float:
                        if currency not in fx_rates_by_currency:
                            fx_rates_by_currency.update(_fx_rates_to_base(
                                {currency}, base, role, sources["marketDataFile"], asof,
                            ))
                        return fx_rates_by_currency[currency]

                    value = price_source_swap(
                        trade, asof=asof, base_currency=base, role=role,
                        curves=candidate_curves, curve_inputs=curve_inputs,
                        source_identity=source_identity, fixings=fixings,
                        fx_rate_for_currency=fx_rate_for_currency,
                        use_at_par_curves=use_at_par_curves,
                        use_at_par_trades=use_at_par_trades,
                    )
                except (CurveBuildingPortfolioError, KeyError, RuntimeError, ValueError) as exc:
                    statuses.append(CurveBuildingTradeStatus(
                        ordinal, trade_id, trade_type, DEFERRED_SWAP,
                        f"generic source Swap pricing deferred: {exc}",
                    ))
                else:
                    swap_valuations.append(value)
                    statuses.append(CurveBuildingTradeStatus(
                        ordinal, trade_id, trade_type, PRICED,
                        "selected source schedules, curves, fixings, and FX were applied",
                    ))
            else:
                statuses.append(CurveBuildingTradeStatus(
                    ordinal, trade_id, trade_type, UNSUPPORTED_PRODUCT,
                    f"no deterministic pricing adapter is available for {trade_type}",
                ))
    finally:
        ql.Settings.instance().evaluationDate = previous_date

    if builder_path.read_bytes() != builder_bytes:
        raise CurveBuildingPortfolioError("shared curveconfig.xml changed during pricing")
    for name, path in paths.items():
        if path.read_bytes() != sources[name]:
            raise CurveBuildingPortfolioError(f"raw ORE source changed during pricing: {name}")
    hashes = {name: sha256(raw).hexdigest() for name, raw in sources.items()}
    hashes["sharedCurveConfigFile"] = sha256(builder_bytes).hexdigest()
    hashes.update(dict(extra_hashes))
    counts = Counter(row.status for row in statuses)
    blockers = []
    if counts[DEFERRED_SWAP]:
        blockers.append(
            f"active NPV is incomplete: {counts[DEFERRED_SWAP]} unique Swap rows are deferred"
        )
    if counts[DUPLICATE_ID]:
        blockers.append(
            f"{counts[DUPLICATE_ID]} duplicate-ID rows use first-occurrence ORE semantics"
        )
    if counts[UNSUPPORTED_PRODUCT]:
        blockers.append(f"{counts[UNSUPPORTED_PRODUCT]} product rows could not be priced")
    if "cashflow" in active:
        blockers.append("active cashflow analytic is not emitted by the NPV excerpt route")
    blockers.extend(
        f"active {name} analytic is outside the NPV excerpt slice"
        for name in sorted(set(active) - {"npv", "cashflow"})
    )
    all_valuations = [*fra_valuations, *swap_valuations]
    all_valuations.sort(key=lambda item: item.trade_id)
    report_rows = tuple(
        replace(
            item.report_row,
            npv_local=0.0 if abs(item.report_row.npv_local) < 0.0000005
            else item.report_row.npv_local,
            npv_base=0.0 if item.report_row.npv_base is not None
            and abs(item.report_row.npv_base) < 0.0000005
            else item.report_row.npv_base,
        )
        for item in all_valuations
    )
    excerpt = render_ore_npv_report(
        report_rows,
        number_format=OreNpvNumberFormat.SOURCE_FIXED,
    )
    return CurveBuildingPortfolioResult(
        entrypoint, asof, base, hashes, tuple(statuses), tuple(fra_valuations),
        tuple(swap_valuations), tuple(sorted(active)), active_outputs,
        tuple(blockers), excerpt,
    )
