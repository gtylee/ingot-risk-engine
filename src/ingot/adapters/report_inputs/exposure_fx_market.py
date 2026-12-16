"""Bounded source-backed additional results for the Exposure EUR/USD portfolio."""
from __future__ import annotations
from dataclasses import replace
from datetime import date
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET
import QuantLib as ql
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly
from ingot.adapters.market_inputs.exposure_fx_vol import ExposureFxVolClosure
from ingot.domain import EvaluatedFXForward, FXForward, RunRequest
from ingot.market_types import BuiltMarket
from ingot.market.fx import fx_spot_conversion_factor, physical_fx_forward_notional
from ingot.adapters.report_inputs.exposure_fx_source import (
    _FORWARD_SOURCE_PAIR, _market_fx_to_base, _required_text, _source_pay_date,
)
from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention, resolve_fx_value_date
from ingot.market.ql_conventions import _bday
from ingot.adapters.report_inputs.exposure_fx_types import ExposureFxAdditionalResultsError
from ingot.adapters.report_inputs.exposure_fx_source import _portfolio_path

def _discover_entrypoint(request: RunRequest) -> Path:
    if request.ore_file is not None:
        return Path(request.ore_file)
    portfolio_path = _portfolio_path(request).resolve()
    configured = request.source_files.get("pricingEnginesFile") if request.source_files else None
    if configured is not None:
        engine_path = Path(configured).resolve()
    else:
        engine_candidates = []
        for candidate in request.market_config_file.parent.glob("*.xml"):
            try:
                if ET.parse(candidate).getroot().tag == "PricingEngines":
                    engine_candidates.append(candidate.resolve())
            except (OSError, ET.ParseError):
                continue
        if len(engine_candidates) != 1:
            raise ExposureFxAdditionalResultsError("one configured PricingEngines source is required")
        engine_path = engine_candidates[0]
    entrypoints = []
    for candidate in request.input_dir.glob("*.xml"):
        try:
            root = ET.parse(candidate).getroot()
        except (OSError, ET.ParseError):
            continue
        setup = root.find("./Setup")
        if root.tag != "ORE" or setup is None:
            continue
        refs = {(node.get("name") or "").strip(): (node.text or "").strip()
                for node in setup.findall("./Parameter")}
        raw_portfolio = Path(refs.get("portfolioFile", ""))
        raw_engine = Path(refs.get("pricingEnginesFile", ""))
        resolved_portfolio = raw_portfolio if raw_portfolio.is_absolute() else request.input_dir / raw_portfolio
        resolved_engine = raw_engine if raw_engine.is_absolute() else request.input_dir / raw_engine
        if (resolved_portfolio.resolve() == portfolio_path
                and resolved_engine.resolve() == engine_path):
            entrypoints.append(candidate)
    if len(entrypoints) != 1:
        raise ExposureFxAdditionalResultsError("one matching ORE entrypoint is required")
    return entrypoints[0]


def _configured_file(request: RunRequest, role: str) -> Path:
    configured = request.source_files.get(role) if request.source_files else None
    if configured is not None:
        return Path(configured)
    root = ET.parse(_discover_entrypoint(request)).getroot()
    value = next(((node.text or "").strip() for node in root.findall("./Setup/Parameter")
                  if node.get("name") == role), "")
    if not value:
        raise ExposureFxAdditionalResultsError(f"ORE Setup is missing {role}")
    candidate = Path(value)
    return candidate if candidate.is_absolute() else request.input_dir / candidate


def _validate_source_engine(request: RunRequest) -> tuple[str, str]:
    ore_path = _discover_entrypoint(request)
    try:
        ore_raw = ore_path.read_bytes()
    except OSError as exc:
        raise ExposureFxAdditionalResultsError("configured ORE entrypoint is unavailable") from exc
    ore_digest = sha256(ore_raw).hexdigest()
    try:
        ore_root = ET.fromstring(ore_raw)
    except ET.ParseError as exc:
        raise ExposureFxAdditionalResultsError("configured ORE entrypoint is invalid") from exc
    if ore_root.tag != "ORE":
        raise ExposureFxAdditionalResultsError("configured entrypoint must have an ORE root")
    if ore_root.tag != "ORE":
        raise ExposureFxAdditionalResultsError("configured entrypoint must have an ORE root")
    setup = ore_root.find("./Setup")
    if setup is None:
        raise ExposureFxAdditionalResultsError("configured ORE entrypoint is missing Setup")
    configured = _required_text(setup, "./Parameter[@name='pricingEnginesFile']", "pricing engine path")
    raw_engine_path = Path(configured)
    engine_path = (raw_engine_path if raw_engine_path.is_absolute()
                   else request.input_dir / raw_engine_path).resolve()
    if engine_path != _configured_file(request, "pricingEnginesFile").resolve():
        raise ExposureFxAdditionalResultsError("ORE pricing engine reference differs from resolved request")
    try:
        engine_raw = engine_path.read_bytes()
    except OSError as exc:
        raise ExposureFxAdditionalResultsError("configured pricing engine file is unavailable") from exc
    engine_digest = sha256(engine_raw).hexdigest()
    try:
        engine_root = ET.fromstring(engine_raw)
    except ET.ParseError as exc:
        raise ExposureFxAdditionalResultsError("configured pricing engine file is invalid") from exc
    if engine_root.tag != "PricingEngines":
        raise ExposureFxAdditionalResultsError("configured pricing engine file must have PricingEngines root")
    if engine_root.tag != "PricingEngines":
        raise ExposureFxAdditionalResultsError("configured pricing engine file must have PricingEngines root")
    for product_type, model, engine in (
        ("FxForward", "DiscountedCashflows", "DiscountingFxForwardEngine"),
        ("FxOption", "GarmanKohlhagen", "AnalyticEuropeanEngine"),
    ):
        products = [node for node in engine_root.findall("./Product") if node.get("type") == product_type]
        if len(products) != 1:
            raise ExposureFxAdditionalResultsError(f"pricing engine file must select one {product_type} engine")
        product = products[0]
        if (product.attrib != {"type": product_type}
                or [child.tag for child in product] != ["Model", "ModelParameters", "Engine", "EngineParameters"]
                or product.findtext("./Model", "").strip() != model
                or product.findtext("./Engine", "").strip() != engine
                or any(list(product.find(tag)) or (product.findtext(tag) or "").strip()
                       for tag in ("./ModelParameters", "./EngineParameters"))):
            raise ExposureFxAdditionalResultsError(
                f"{product_type} pricing engine is outside supported {model}/{engine} configuration"
            )
    return ore_digest, engine_digest

def _reverse_delivery_date(
    trade: FXForward, *, request: RunRequest, pair: tuple[str, str],
) -> date:
    """Bind reciprocity to a single verified source convention, not to trade orientation."""
    if (trade.settlement != "Physical" or trade.payment_date is not None
            or trade.maturity < request.context.asof):
        raise ExposureFxAdditionalResultsError(
            "reverse physical FX forward requires a regular value date without a payment override")
    direct = resolve_fx_spot_convention(request.conventions_file, pair[::-1])
    reverse = resolve_fx_spot_convention(request.conventions_file, pair)
    if (direct.identifier != reverse.identifier
            or _bday(reverse.business_day_convention) != ql.Following):
        raise ExposureFxAdditionalResultsError(
            "reverse physical FX forward requires the same Following convention in both quote directions")
    payment = resolve_fx_value_date(trade.maturity, reverse)
    if payment != _source_pay_date(trade.maturity, request.conventions_file):
        raise ExposureFxAdditionalResultsError(
            "reverse physical FX forward payment differs from the verified ordinary convention")
    if trade.maturity == request.context.asof and payment != trade.maturity:
        raise ExposureFxAdditionalResultsError(
            "reverse physical FX forward with a value date reached but unpaid balance is unsupported")
    # The verified reverse route does not model FX scenario settlement carry
    # between a value date and delivery. A shared lag is not sufficient.
    if direct.spot_days != 0 or reverse.spot_days != 0:
        raise ExposureFxAdditionalResultsError(
            "reverse physical FX forward requires zero SpotDays in both source directions")
    return payment


def _evaluations(
    request: RunRequest, market: BuiltMarket, *,
    reciprocal_source_pair: tuple[str, str] | None = None,
) -> tuple[EvaluatedFXForward, ...]:
    result = []
    from ingot.market.evaluation import evaluate_cashflows
    for trade in request.portfolio:
        assert isinstance(trade, FXForward)
        pair = (trade.bought_currency, trade.sold_currency)
        reverse_payment = None
        if pair != _FORWARD_SOURCE_PAIR:
            if (pair != _FORWARD_SOURCE_PAIR[::-1] or reciprocal_source_pair != pair[::-1]
                    or reciprocal_source_pair not in market.fx_spots_asof):
                raise ExposureFxAdditionalResultsError(
                    "only the selected ordinary physical FX forward pair and its proven reciprocal are supported")
            reverse_payment = _reverse_delivery_date(trade, request=request, pair=pair)
        if trade.settlement == "Cash":
            if (trade.settlement_currency != trade.sold_currency
                    or trade.fixing_date <= request.context.asof):
                raise ExposureFxAdditionalResultsError(
                    "only future cash FX forwards settling in the sold currency are supported")
            convention = resolve_fx_spot_convention(
                request.conventions_file, (trade.bought_currency, trade.sold_currency),
                index_name=trade.fixing_index)
            resolved = replace(
                request, portfolio=(trade,), fx_settlement_dates={trade.trade_id: trade.payment_date},
                fx_spot_conventions={trade.trade_id: convention})
            result.extend(evaluate_cashflows(resolved, (), market))
            continue
        pay_date = reverse_payment or trade.payment_date or _source_pay_date(
            trade.maturity, request.conventions_file)
        if pay_date < trade.maturity:
            raise ExposureFxAdditionalResultsError("source FX pay date precedes contract value date")
        if pay_date < request.context.asof:
            raise ExposureFxAdditionalResultsError(
                f"FX forward {trade.trade_id} settled before the valuation date; historical settlement is unsupported"
            )
        ql_pay = ql.Date(pay_date.day, pay_date.month, pay_date.year)
        bought_df = float(market.discount_curves[trade.bought_currency].discount(ql_pay))
        sold_df = float(market.discount_curves[trade.sold_currency].discount(ql_pay))
        traded_spot = fx_spot_conversion_factor(
            market.fx_spots_asof, trade.bought_currency, trade.sold_currency)
        if pay_date == request.context.asof:
            # The source default same-day event has already occurred;
            # FxForward::notional() uses its physical sold-leg fallback.
            notional, notional_currency = trade.sold_amount, trade.sold_currency
        else:
            notional, notional_currency = physical_fx_forward_notional(
                trade.bought_currency, trade.bought_amount,
                trade.sold_currency, trade.sold_amount, traded_spot * bought_df / sold_df)
        result.append(EvaluatedFXForward(
            trade.trade_id, bought_df, sold_df,
            _market_fx_to_base(market, trade.bought_currency),
            _market_fx_to_base(market, trade.sold_currency),
            trade.sold_currency, notional_currency, notional, pay_date,
            bought_fx_to_sold=traded_spot,
        ))
    return tuple(result)

def _resolve_selected_market(
    request: RunRequest,
    assembly: ExposureMarketAssembly | None = None,
) -> tuple[ExposureMarketAssembly, BuiltMarket, ExposureFxVolClosure]:
    """Bind FX reporting to the selected pricing role of the source assembly."""
    if not isinstance(request, RunRequest):
        raise ExposureFxAdditionalResultsError("FX report request must be a typed RunRequest")
    if assembly is None:
        try:
            assembly = assemble_exposure_market(request.ore_file or _discover_entrypoint(request))
        except ExposureMarketAssemblyError as exc:
            raise ExposureFxAdditionalResultsError(str(exc)) from exc
    if not isinstance(assembly, ExposureMarketAssembly):
        raise ExposureFxAdditionalResultsError("FX reports require a resolved Exposure market assembly")
    try:
        assembly.assert_sources_unchanged()
    except ExposureMarketAssemblyError as exc:
        raise ExposureFxAdditionalResultsError(str(exc)) from exc
    if assembly.entrypoint != (request.ore_file or _discover_entrypoint(request)).resolve():
        raise ExposureFxAdditionalResultsError("FX request and market assembly use different ORE entrypoints")
    required_product = "FxForward" if request.portfolio else "FxOption"
    if required_product not in set(assembly.product_types):
        raise ExposureFxAdditionalResultsError(
            f"FX market assembly must preserve the requested raw {required_product} portfolio")
    request_files = {
        "curveConfigFile": request.curve_config_file,
        "conventionsFile": request.conventions_file,
        "marketDataFile": request.market_data_file,
        "marketConfigFile": request.market_config_file,
        "portfolioFile": _portfolio_path(request),
        "pricingEnginesFile": _configured_file(request, "pricingEnginesFile"),
    }
    if request.fixing_data_file is None:
        raise ExposureFxAdditionalResultsError("FX request requires the source fixing file")
    request_files["fixingDataFile"] = request.fixing_data_file
    for name, path in request_files.items():
        if Path(path).resolve() != assembly.source_files[name]:
            raise ExposureFxAdditionalResultsError(
                f"request {name} differs from the selected Exposure market assembly")
    if request.context.asof != assembly.asof:
        raise ExposureFxAdditionalResultsError("source market and request as-of dates differ")
    role = assembly.roles.get("pricing")
    if (role is None or role.selector.requested_configuration != request.market_configuration
            or role.selector.selected_configuration != request.market_configuration):
        raise ExposureFxAdditionalResultsError(
            "selected Exposure pricing configuration must match the request without fallback")
    discount_mapping = role.selector.objects["DiscountingCurves"].values
    curves = dict(role.discount_curves)
    for currency, reference in discount_mapping.items():
        if reference in assembly.available_curves:
            curves.setdefault(currency, assembly.available_curves[reference])
    if not curves or any(curve.referenceDate() != ql.Date.from_date(assembly.asof)
                         for curve in curves.values()):
        raise ExposureFxAdditionalResultsError("selected FX discount curves are missing or have wrong dates")
    spots = {(pair[:3], pair[3:]): value for pair, value in role.fx_spots.items()}
    if not spots:
        raise ExposureFxAdditionalResultsError("selected FX pricing role has no source spots")
    volatilities = dict(role.fx_volatilities)
    for pair, spot in role.fx_spots.items():
        volatility = volatilities.get(pair)
        if volatility and (volatility.spot != spot or volatility.asof != assembly.asof):
            raise ExposureFxAdditionalResultsError(f"selected FX spot and volatility differ for {pair}")
    source_hashes = (
        ("curveconfig", assembly.source_sha256["curveConfigFile"]),
        ("conventions", assembly.source_sha256["conventionsFile"]),
        ("market", assembly.source_sha256["marketDataFile"]),
    )
    provenance = {}
    for currency, curve in curves.items():
        reference = discount_mapping.get(currency)
        quote_hash = assembly.curve_quote_key_sha256.get(reference.rsplit("/", 1)[-1]) if reference else None
        if not reference or assembly.available_curves.get(reference) is not curve:
            raise ExposureFxAdditionalResultsError(f"selected FX curve provenance is incomplete for {currency}")
        curve_provenance = {"curve_id": reference.rsplit("/", 1)[-1], "source_sha256": source_hashes}
        if quote_hash:
            curve_provenance["quote_key_sha256"] = quote_hash
        provenance[f"discount:{currency}"] = curve_provenance
    for pair, spot in role.fx_spots.items():
        volatility = volatilities.get(pair)
        provenance[f"fxspot:{pair[:3]}/{pair[3:]}"] = {
            "source_quote_id": volatility.spot_quote_id if volatility else f"FX/RATE/{pair[:3]}/{pair[3:]}",
            "source_value": spot, "source_sha256": source_hashes,
        }
    # ORE exposes a raw settlement spot for option/fixing forecasts and a
    # rolled as-of FX rate for conversion and deliverable forward valuation.
    from ingot.market.ql_conventions import fx_value_date
    rolled = {}
    for pair, raw in spots.items():
        convention = resolve_fx_spot_convention(request.conventions_file, pair)
        spot_date = ql.Date.from_date(fx_value_date(assembly.asof, convention))
        if not all(ccy in curves for ccy in pair):
            raise ExposureFxAdditionalResultsError(f"selected FX pair {pair} lacks both discount curves")
        rolled[pair] = raw * curves[pair[1]].discount(spot_date) / curves[pair[0]].discount(spot_date)
    market = BuiltMarket(assembly.asof, request.context.base_currency, curves, {}, rolled, {}, provenance,
                         fx_spots_raw=spots)
    try:
        currencies = {ccy for pair in market.fx_spots_asof for ccy in pair}
        currencies.add(market.base_currency)
        for currency in currencies:
            fx_spot_conversion_factor(market.fx_spots_asof, currency, market.base_currency)
    except ValueError as exc:
        raise ExposureFxAdditionalResultsError(
            f"selected source market cannot convert FX values to base {market.base_currency}: {exc}") from exc
    assembly.assert_sources_unchanged()
    return assembly, market, volatilities
