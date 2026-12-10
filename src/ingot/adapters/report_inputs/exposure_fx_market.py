"""Bounded source-backed additional results for the Exposure EUR/USD portfolio."""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET
import QuantLib as ql
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_exposure_market_types import ExposureMarketAssembly, ExposureMarketAssemblyError
from ingot.adapters.market_inputs.exposure_fx_vol import ExposureFxVolClosure
from ingot.domain import EvaluatedFXForward, FXForward, RunRequest
from ingot.market_types import BuiltMarket
from ingot.market.fx import fx_spot_conversion_factor, physical_fx_forward_notional
from ingot.adapters.report_inputs.exposure_fx_source import _market_fx_to_base, _required_text, _source_pay_date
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

def _evaluations(request: RunRequest, market: BuiltMarket) -> tuple[EvaluatedFXForward, ...]:
    result = []
    for trade in request.portfolio:
        assert isinstance(trade, FXForward)
        if (trade.bought_currency, trade.sold_currency) != ("EUR", "USD"):
            raise ExposureFxAdditionalResultsError(
                "only source-oriented EUR-bought/USD-sold physical forwards are supported"
            )
        pay_date = _source_pay_date(trade.maturity, request.conventions_file)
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
    if set(assembly.product_types) != {"FxForward", "FxOption"}:
        raise ExposureFxAdditionalResultsError("FX market assembly must preserve the raw forward and option portfolio")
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
    if request.context.base_currency not in {"EUR", "USD"}:
        raise ExposureFxAdditionalResultsError(
            f"the pinned EUR/USD market supports EUR or USD report bases, not {request.context.base_currency!r}"
        )

    role = assembly.roles.get("pricing")
    if (role is None
            or role.selector.requested_configuration != request.market_configuration
            or role.selector.requested_configuration != "xois_eur"
            or role.selector.selected_configuration != "xois_eur"):
        raise ExposureFxAdditionalResultsError(
            "selected Exposure pricing configuration must be xois_eur without fallback")
    discount_mapping = role.selector.objects["DiscountingCurves"].values
    expected_discount = {"EUR": "Yield/EUR/EUR1D", "USD": "Yield/USD/USD-IN-EUR"}
    if any(discount_mapping.get(currency) != reference
           for currency, reference in expected_discount.items()):
        raise ExposureFxAdditionalResultsError(
            "selected Exposure pricing configuration must use EUR1D and USD-IN-EUR curves")
    if role.selector.objects["FxSpots"].values.get("EURUSD") != "FX/EUR/USD":
        raise ExposureFxAdditionalResultsError("selected pricing configuration has no FX/EUR/USD source spot")
    if role.selector.objects["FxVolatilities"].values.get("EURUSD") != "FXVolatility/EUR/USD/EURUSD":
        raise ExposureFxAdditionalResultsError("selected pricing configuration has no source EUR/USD FX volatility")
    try:
        eur_curve = role.discount_curves["EUR"]
        usd_curve = role.discount_curves["USD"]
        spot = role.fx_spots["EURUSD"]
        volatility = role.fx_volatilities["EURUSD"]
    except KeyError as exc:
        raise ExposureFxAdditionalResultsError("selected FX pricing role is missing curves, spot, or volatility") from exc
    expected_curve_objects = {
        "EUR": assembly.available_curves[expected_discount["EUR"]],
        "USD": assembly.available_curves[expected_discount["USD"]],
    }
    if eur_curve is not expected_curve_objects["EUR"] or usd_curve is not expected_curve_objects["USD"]:
        raise ExposureFxAdditionalResultsError("FX report curves differ from the selected pricing role objects")
    if (eur_curve.referenceDate() != ql.Date.from_date(assembly.asof)
            or usd_curve.referenceDate() != ql.Date.from_date(assembly.asof)):
        raise ExposureFxAdditionalResultsError("FX report curve reference dates must match the selected as-of date")
    if (volatility.pair != "EURUSD" or volatility.curve_id != "EURUSD"
            or volatility.spot_quote_id != "FX/RATE/EUR/USD" or volatility.spot != spot
            or volatility.asof != assembly.asof):
        raise ExposureFxAdditionalResultsError("selected EUR/USD volatility differs from the source spot or date")
    source_hashes = (
        ("curveconfig", assembly.source_sha256["curveConfigFile"]),
        ("conventions", assembly.source_sha256["conventionsFile"]),
        ("market", assembly.source_sha256["marketDataFile"]),
    )
    quote_key_sha256 = assembly.curve_quote_key_sha256.get("USD-IN-EUR")
    if (any(len(digest) != 64 for _, digest in source_hashes)
            or quote_key_sha256 is None or len(quote_key_sha256) != 64):
        raise ExposureFxAdditionalResultsError("selected FX pricing role has incomplete source provenance")
    provenance = {
        "discount:EUR": {
            "curve_id": "EUR1D", "source_sha256": source_hashes,
            "quote_key_sha256": quote_key_sha256,
        },
        "discount:USD": {
            "curve_id": "USD-IN-EUR", "source_sha256": source_hashes,
            "quote_key_sha256": quote_key_sha256,
        },
        "fxspot:EUR/USD": {
            "source_quote_id": volatility.spot_quote_id,
            "source_value": spot, "source_sha256": source_hashes,
            "quote_key_sha256": quote_key_sha256,
        },
    }
    market = BuiltMarket(
        assembly.asof, request.context.base_currency,
        {"EUR": eur_curve, "USD": usd_curve}, {},
        {("EUR", "USD"): spot}, {}, provenance,
    )
    try:
        for currency in ("EUR", "USD"):
            fx_spot_conversion_factor(market.fx_spots_asof, currency, market.base_currency)
    except ValueError as exc:
        raise ExposureFxAdditionalResultsError(
            f"selected source market cannot convert EUR/USD values to base {market.base_currency}: {exc}"
        ) from exc
    assembly.assert_sources_unchanged()
    return assembly, market, volatility
