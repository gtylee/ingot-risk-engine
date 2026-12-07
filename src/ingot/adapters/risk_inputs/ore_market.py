"""Pricing sensitivities over unchanged, supported raw ORE pricing inputs."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.adapters.ore_input import read_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.risk_inputs.fx_spot_source import selected_fx_spot_binding
from ingot.adapters.risk_inputs.ore_fx_risk_market import load_fx_risk_market_snapshot
from ingot.market import (compile_cashflow_specs, evaluate_cashflows,
                          CONTRACTUAL_PERIOD_FORWARD, NAMED_INDEX_FORWARD)
from ingot.market.build import build_market_from_snapshot
from ingot.market_graph import DependencyNode, MarketBuildCache, MarketDependencyGraph
from ingot.market_graph.cache import stable_digest
from ingot.pricing import price
from ingot.risk_factors import QuoteKey, RiskFactorKey, RiskFactorRegistry
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.sensitivity.fx_spot import FxSpotNodeBinding
from ingot.sensitivity.repricing import (RepricingResult, ScenarioValuation,
                                         reprice_factor_sensitivities)
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError
from ingot.adapters.risk_inputs.ore_stress import ResolvedStressShift
from ingot.domain import RunRequest


@dataclass(frozen=True, slots=True)
class RawPricingSensitivity:
    asof: date
    currency: str
    trade_ids: tuple[str, ...]
    result: RepricingResult


@dataclass(frozen=True, slots=True)
class RawPricingStress:
    asof: date
    currency: str
    trade_ids: tuple[str, ...]
    case_name: str
    base_npv: float
    stressed_npv: float
    delta_pnl: float
    quote_changes: tuple[tuple[RiskFactorKey, str, float, float], ...]


def _price_raw_state(request, snapshot, quote_values: Mapping[str, float],
                     selected_trades: tuple[str, ...], use_at_par: bool,
                     curves_at_par: bool, cashflow_specs) -> float:
    """Build and price one quote state through the existing raw ORE slice."""
    curve_quotes = {curve_id: tuple((qid, quote_values[qid]) for qid, _ in entries)
                    for curve_id, entries in snapshot.curve_quotes.items()}
    fx_spots = {pair: quote_values[f"FX/RATE/{pair[0]}/{pair[1]}"]
                for pair in snapshot.fx_spots}
    state = replace(snapshot, quote_values=dict(quote_values),
                     curve_quotes=curve_quotes, fx_spots=fx_spots)
    with coupon_mode(curves_at_par):
        market = build_market_from_snapshot(request, state)
    with coupon_mode(use_at_par):
        flows = evaluate_cashflows(
            request, cashflow_specs, market,
            projection_mode=(CONTRACTUAL_PERIOD_FORWARD if use_at_par else NAMED_INDEX_FORWARD))
        priced = price(request.context, request.portfolio, flows, market)
    npv = sum(priced.npvs[trade_id] for trade_id in selected_trades)
    if not isfinite(npv):
        raise ValueError("non-finite raw pricing NPV")
    return float(npv)


def _coupon_policy(ore_xml: Path, name: str) -> bool:
    setup = ET.parse(ore_xml).getroot().find("./Setup")
    if setup is None:
        raise UnsupportedSensitivityError("raw request lacks Setup coupon policy")
    values = [((node.text or "").strip().casefold()) for node in setup.findall("./Parameter")
              if node.get("name") == name]
    if len(values) > 1 or (values and values[0] not in {"y", "n", "true", "false", "1", "0"}):
        raise UnsupportedSensitivityError(f"unsupported {name} setting")
    return not values or values[0] in {"y", "true", "1"}


def _verify_layout(shift: ResolvedShift | ResolvedStressShift, registry: RiskFactorRegistry,
                   layout_version: str) -> None:
    key = shift.key
    if key.kind == "DISCOUNT_CURVE":
        expected_type, expected_name = "discountcurve", key.qualifier
        expected_role = "DiscountingCurves"
        valid_bucket = key.coordinate_value("pillar") is not None
    elif key.kind == "INDEX_CURVE":
        expected_type, expected_name = "indexcurve", key.qualifier
        expected_role = "IndexForwardingCurves"
        valid_bucket = key.coordinate_value("tenor") is not None
    elif key.kind == "FX_SPOT":
        expected_type, expected_name = "fxspot", key.qualifier.replace("/", "")
        expected_role = "FxSpots"
        valid_bucket = not key.coordinate
    else:
        raise UnsupportedSensitivityError("unsupported ORE factor family")
    if (not valid_bucket or shift.source_role != expected_role
            or shift.label.ore_type.casefold() != expected_type
            or shift.label.name.upper() != expected_name.upper()):
        raise UnsupportedSensitivityError("ORE factor family, source role, qualifier or bucket differs from semantic key")
    try:
        registered = registry.encode(key, layout_version)
    except (KeyError, ValueError) as exc:
        raise UnsupportedSensitivityError("factor is absent from requested ORE layout") from exc
    if registered != shift.label:
        raise UnsupportedSensitivityError("ORE factor label differs from explicit registry layout")


def _configured_yield_curve_currency(curve_config_file: Path, curve_id: str) -> str:
    root = ET.parse(curve_config_file).getroot()
    matches = [node for node in root.findall("./YieldCurves/YieldCurve")
               if (node.findtext("./CurveId") or "").strip() == curve_id]
    if len(matches) != 1:
        raise UnsupportedSensitivityError("selected quote curve must resolve to one configured yield curve")
    currency = (matches[0].findtext("./Currency") or "").strip().upper()
    if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
        raise UnsupportedSensitivityError("selected yield curve must declare an explicit currency")
    return currency


def _source_quote_id(shift: ResolvedShift | ResolvedStressShift,
                     registry: RiskFactorRegistry, snapshot,
                     base_currency: str, curve_config_file: Path) -> str:
    if not isinstance(shift.source_key, QuoteKey):
        raise UnsupportedSensitivityError("built-node shifts cannot be converted to raw quote bumps")
    definition = registry.resolve(shift.key)
    if (definition.source_key != shift.source_key or definition.representation != shift.representation
            or definition.unit != shift.unit or definition.currency != shift.currency
            or definition.domain != shift.domain):
        raise UnsupportedSensitivityError("resolved shift differs from registered raw factor")
    qid = shift.source_key.value
    if qid not in snapshot.quote_values:
        raise UnsupportedSensitivityError(f"source quote {qid!r} is absent from selected market")
    if shift.key.kind in {"DISCOUNT_CURVE", "INDEX_CURVE"}:
        if shift.key.kind == "DISCOUNT_CURVE":
            role = "DiscountingCurves"
            currency = definition.currency
            mapping = snapshot.currency_discount_curves
            if currency is None or shift.currency != currency:
                raise UnsupportedSensitivityError("discount sensitivity currency differs from selected ORE role")
            if shift.key.qualifier != currency:
                raise UnsupportedSensitivityError("discount factor qualifier differs from its explicit currency")
            curve_id = mapping.get(currency)
            coordinate = shift.key.coordinate_value("pillar")
        else:
            role = "IndexForwardingCurves"
            currency = definition.currency
            mapping = snapshot.index_forward_curves
            if currency is None or shift.currency != currency:
                raise UnsupportedSensitivityError("index sensitivity currency differs from selected ORE role")
            curve_id = mapping.get(shift.key.qualifier)
            coordinate = shift.key.coordinate_value("tenor")
        if shift.source_role != role or not curve_id:
            raise UnsupportedSensitivityError("factor is absent from its configured ORE market role")
        selected = snapshot.curve_quotes.get(curve_id, ())
        parts = qid.split("/")
        if (shift.unit != "decimal" or shift.domain != "interest_rate" or not coordinate
                or (qid, snapshot.quote_values[qid]) not in selected):
            raise UnsupportedSensitivityError(
                "raw curve shift must bind a registered quote to the selected role and bucket")
        if shift.representation == "zero_rate":
            if (len(parts) != 6 or parts[0].upper() != "ZERO" or parts[1].upper() != "RATE"
                    or parts[2].upper() != currency or parts[3] != curve_id
                    or qid.rsplit("/", 1)[-1].upper() != coordinate.upper()):
                raise UnsupportedSensitivityError(
                    "raw zero-rate shift must bind the selected curve, currency, and bucket")
        elif shift.representation == "market_rate" and shift.key.kind == "INDEX_CURVE":
            if _configured_yield_curve_currency(curve_config_file, curve_id) != currency:
                raise UnsupportedSensitivityError(
                    "market-rate source currency differs from its selected index curve")
            if len(parts) < 2 or parts[-1].upper() != coordinate.upper():
                raise UnsupportedSensitivityError(
                    "raw market-rate quote differs from the selected index bucket")
        else:
            raise UnsupportedSensitivityError("unsupported raw curve quote representation")
    elif shift.key.kind == "FX_SPOT":
        selected_fx_spot_binding(shift, snapshot, base_currency)
    else:
        raise UnsupportedSensitivityError("unsupported raw source factor")
    return qid


def reprice_raw_request(ore_xml: Path, *, shifts: Sequence[ResolvedShift],
                        registry: RiskFactorRegistry, layout_version: str,
                        compute_gamma: bool,
                        trade_ids: Sequence[str] | None = None,
                        request: RunRequest | None = None,
                        cache: MarketBuildCache | None = None,
                        cross_pairs: Sequence[tuple[RiskFactorKey, RiskFactorKey]] = ()
                        ) -> RawPricingSensitivity:
    """Bump selected raw quote IDs and independently rebuild and price each state.

    Cache entries contain quote data only; every scenario constructs a fresh
    BuiltMarket and evaluated cashflows. No live QuantLib curve is cached.
    FX shifts are applied in oriented ORE node units, then mapped back to their
    explicitly selected raw quotes before each independent market rebuild.
    """
    if (not isinstance(compute_gamma, bool) or not isinstance(registry, RiskFactorRegistry)
            or not isinstance(layout_version, str) or not layout_version.strip()):
        raise UnsupportedSensitivityError("explicit gamma flag, registry and layout version required")
    if request is None:
        request = read_request(Path(ore_xml))
    elif not isinstance(request, RunRequest):
        raise UnsupportedSensitivityError("an explicit typed RunRequest is required")
    use_at_par = _coupon_policy(Path(ore_xml), "useAtParCouponsTrades")
    curves_at_par = _coupon_policy(Path(ore_xml), "useAtParCouponsCurves")
    specs = tuple(shifts)
    if not specs or len({s.key for s in specs}) != len(specs):
        raise UnsupportedSensitivityError("unique resolved raw shifts required")
    snapshot = load_market_snapshot(request, risk_factor_keys=tuple(shift.key for shift in specs))
    fx_specs = tuple(shift for shift in specs if shift.key.kind == "FX_SPOT")
    selected_fx_bindings = {}
    if fx_specs:
        snapshot, selected_fx_bindings = load_fx_risk_market_snapshot(
            Path(ore_xml), request, snapshot, fx_specs)
    selected_trades = tuple(trade_ids) if trade_ids is not None else tuple(t.trade_id for t in request.portfolio)
    portfolio_ids = {trade.trade_id for trade in request.portfolio}
    if not selected_trades or len(set(selected_trades)) != len(selected_trades) or any(
            trade_id not in portfolio_ids for trade_id in selected_trades):
        raise UnsupportedSensitivityError("trade_ids must identify unique existing trades")
    source_ids: dict[RiskFactorKey, str] = {}
    fx_bindings: dict[RiskFactorKey, FxSpotNodeBinding] = {}
    for shift in specs:
        _verify_layout(shift, registry, layout_version)
        qid = _source_quote_id(shift, registry, snapshot, request.context.base_currency,
                               request.curve_config_file)
        if qid in source_ids.values():
            raise UnsupportedSensitivityError("one raw quote cannot have multiple sensitivity keys")
        source_ids[shift.key] = qid
        if shift.key.kind == "FX_SPOT":
            if shift.fx_spot_binding is None:
                raise UnsupportedSensitivityError("FX sensitivity lacks its explicit node/source binding")
            fx_bindings[shift.key] = selected_fx_bindings[shift.key]
    file_hashes = tuple((str(path), sha256(path.read_bytes()).hexdigest()) for path in
                        (request.market_data_file, request.curve_config_file,
                         request.conventions_file, request.market_config_file,
                         *( (request.fixing_data_file,) if request.fixing_data_file else () )))
    ore_digest = sha256(Path(ore_xml).read_bytes()).hexdigest()
    graph = MarketDependencyGraph((DependencyNode("raw_quotes", request.market_configuration,
                                                  "1", "selected-quote-data-v1",
                                                  input_keys=("quotes", "fx", "sources", "curve_coupon_policy")),))
    plan = graph.build_plan(request.context.asof)
    market_cache = cache if cache is not None else MarketBuildCache()
    cashflow_specs = compile_cashflow_specs(request, index_overrides=snapshot.index_overrides)

    def evaluate(factor_values: Mapping[RiskFactorKey, float]) -> ScenarioValuation:
        quote_values = dict(snapshot.quote_values)
        for key, qid in source_ids.items():
            source_value = factor_values[key]
            binding = fx_bindings.get(key)
            if binding is not None:
                try:
                    source_value = binding.source_value_from_node(source_value)
                except ValueError as exc:
                    raise UnsupportedSensitivityError("bumped ORE FX node maps to an invalid raw quote") from exc
            quote_values[qid] = source_value
        fx_spots = {pair: quote_values[f"FX/RATE/{pair[0]}/{pair[1]}"]
                    for pair in snapshot.fx_spots}
        cached = market_cache.build(plan, {"quotes": quote_values, "fx": fx_spots,
                                           "sources": file_hashes,
                                           "curve_coupon_policy": curves_at_par},
                                    {"raw_quotes": lambda context: dict(context.inputs)})
        values = cached.values["raw_quotes"]
        npv = _price_raw_state(request, snapshot, values["quotes"], selected_trades,
                               use_at_par, curves_at_par, cashflow_specs)
        valuation_fingerprint = stable_digest((cached.semantic_fingerprint, ore_digest,
                                               use_at_par, selected_trades))
        return ScenarioValuation(npv, valuation_fingerprint,
                                 cached.rebuilt_count, cached.reused_count)

    base_quotes = {
        key: (fx_bindings[key].node_value_from_source(snapshot.quote_values[qid])
              if key in fx_bindings else snapshot.quote_values[qid])
        for key, qid in source_ids.items()
    }
    result = reprice_factor_sensitivities(shifts=specs, base_values=base_quotes,
                                         compute_gamma=compute_gamma, evaluate=evaluate,
                                         cross_pairs=cross_pairs)
    return RawPricingSensitivity(request.context.asof, request.context.base_currency,
                                 selected_trades, result)


def reprice_raw_stress_request(ore_xml: Path, *, case_name: str,
                               shifts: Sequence[ResolvedStressShift],
                               registry: RiskFactorRegistry, layout_version: str,
                               trade_ids: Sequence[str] | None = None) -> RawPricingStress:
    """Apply one simultaneous, source-bound quote stress and reprice both states.

    Stress shifts are absolute or relative raw quote changes. Curve shifts are
    accepted only when their registry definition is a direct selected zero-rate
    quote; a bootstrapped node/par shock needs its own source conversion path.
    """
    if (not case_name or not isinstance(registry, RiskFactorRegistry)
            or not isinstance(layout_version, str) or not layout_version.strip()):
        raise UnsupportedSensitivityError("stress case name, registry and layout version are required")
    specs = tuple(shifts)
    if not specs or len({shift.key for shift in specs}) != len(specs):
        raise UnsupportedSensitivityError("unique resolved stress quote shifts required")
    path = Path(ore_xml)
    request = read_request(path)
    use_at_par = _coupon_policy(path, "useAtParCouponsTrades")
    curves_at_par = _coupon_policy(path, "useAtParCouponsCurves")
    snapshot = load_market_snapshot(request, risk_factor_keys=tuple(shift.key for shift in specs))
    selected_trades = tuple(trade_ids) if trade_ids is not None else tuple(
        trade.trade_id for trade in request.portfolio)
    portfolio_ids = {trade.trade_id for trade in request.portfolio}
    if (not selected_trades or len(set(selected_trades)) != len(selected_trades)
            or any(trade_id not in portfolio_ids for trade_id in selected_trades)):
        raise UnsupportedSensitivityError("trade_ids must identify unique existing trades")

    source_ids: dict[RiskFactorKey, str] = {}
    for shift in specs:
        _verify_layout(shift, registry, layout_version)
        qid = _source_quote_id(shift, registry, snapshot,
                               request.context.base_currency, request.curve_config_file)
        if qid in source_ids.values():
            raise UnsupportedSensitivityError("one raw quote cannot have multiple stress shifts")
        if shift.shift_type not in {"Absolute", "Relative"} or not isfinite(shift.amount):
            raise UnsupportedSensitivityError("stress shift type and amount must be supported and finite")
        source_ids[shift.key] = qid

    bumped = dict(snapshot.quote_values)
    changes = []
    for shift in specs:
        qid = source_ids[shift.key]
        base = snapshot.quote_values[qid]
        amount = shift.amount * base if shift.shift_type == "Relative" else shift.amount
        value = base + amount
        if not isfinite(value) or (shift.key.kind == "FX_SPOT" and value <= 0):
            raise UnsupportedSensitivityError("stressed source quote must remain finite and positive where required")
        bumped[qid] = value
        changes.append((shift.key, qid, base, value))

    cashflow_specs = compile_cashflow_specs(request, index_overrides=snapshot.index_overrides)
    base_npv = _price_raw_state(request, snapshot, snapshot.quote_values, selected_trades,
                                use_at_par, curves_at_par, cashflow_specs)
    stressed_npv = _price_raw_state(request, snapshot, bumped, selected_trades,
                                    use_at_par, curves_at_par, cashflow_specs)
    return RawPricingStress(request.context.asof, request.context.base_currency,
                            selected_trades, case_name, base_npv, stressed_npv,
                            stressed_npv - base_npv, tuple(changes))
