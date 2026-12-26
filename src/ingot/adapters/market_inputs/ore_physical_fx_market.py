"""Build the selected EUR/USD resettable-basis market for ordinary deliverables."""
from hashlib import sha256
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.exposure_ccs_curve_closure import _build_curve_closure
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.ore_market_snapshot import _selected_mappings
from ingot.adapters.product_inputs.ore_fx_forward import is_eur_usd_deliverable
from ingot.domain import FXForward, RunRequest, Swap
from ingot.errors import UnsupportedInputError
from ingot.market.build import normalize_fx_spot
from ingot.market_types import BuiltMarket


PAIR = ("EUR", "USD")
EUR_DISCOUNT = "Yield/EUR/EUR-EONIA"
USD_DISCOUNT = "Yield/USD/USD-IN-EUR"
USD_DOMESTIC = "Yield/USD/USD-FedFunds"
PROJECTIONS = {
    "EUR-EURIBOR-3M": "Yield/EUR/EUR-EURIBOR-3M",
    "EUR-EURIBOR-6M": "Yield/EUR/EUR-EURIBOR-6M",
    "USD-LIBOR-3M": "Yield/USD/USD-LIBOR-3M",
}


def _require_resettable_recipe(request: RunRequest) -> None:
    root = ET.parse(request.curve_config_file)
    nodes = [node for node in root.findall("./YieldCurves/YieldCurve")
             if node.findtext("CurveId") == "USD-IN-EUR"]
    if len(nodes) != 1 or nodes[0].findtext("Currency") != "USD":
        raise UnsupportedInputError("selected USD-IN-EUR curve is missing, duplicated or not USD")
    segments = nodes[0].findall("Segments/*")
    if [(node.tag, node.findtext("Type")) for node in segments] != [
        ("CrossCurrency", "FX Forward"), ("CrossCurrency", "Cross Currency Basis Swap"),
    ]:
        raise UnsupportedInputError("USD-IN-EUR requires FX forwards followed by resettable basis")
    fx, basis = segments
    conventions = ET.parse(request.conventions_file)
    selected = [node for node in conventions.findall("./CrossCurrencyBasis")
                if node.findtext("Id") == basis.findtext("Conventions")]
    if (len(selected) != 1 or (selected[0].findtext("IsResettable") or "").strip().casefold()
            not in {"y", "yes", "true", "1"}
            or basis.findtext("ProjectionCurveDomestic") != "USD-LIBOR-3M"
            or basis.findtext("ProjectionCurveForeign") != "EUR-EURIBOR-3M"
            or any(node.findtext("DiscountCurve") != "EUR-EONIA"
                   or node.findtext("SpotRate") != "FX/RATE/EUR/USD" for node in (fx, basis))):
        raise UnsupportedInputError("USD-IN-EUR resettable basis recipe differs from the selected source roles")


def is_local_fixed(trade, currency: str) -> bool:
    return (isinstance(trade, Swap) and len(trade.legs) == 1
            and trade.legs[0].leg_type == "fixed" and trade.legs[0].currency == currency)


def build_ordinary_fx_market(request: RunRequest) -> BuiltMarket | None:
    """Select a physical FX recipe or defer to ordinary independent curves."""
    has_fx = any(isinstance(t, FXForward) for t in request.portfolio)
    if has_fx:
        from .ordinary_fx_basis import build_mixed_fx_basis_market

        market = build_mixed_fx_basis_market(request)
        if market is not None:
            return market
        if "cashflow" in request.reports:
            raise UnsupportedInputError("cashflow analytic is not supported for portfolios containing FX forwards")
    market = build_eur_usd_physical_market(request)
    if market is None and has_fx and any(
            isinstance(t, Swap) and len(t.legs) == 1 for t in request.portfolio):
        raise UnsupportedInputError("mixed single-fixed-leg pricing requires the selected USD-IN-EUR physical market")
    return market


def build_eur_usd_physical_market(request: RunRequest) -> BuiltMarket | None:
    """Bind the scoped physical book to its source pricing and bootstrap roles."""
    forwards = tuple(trade for trade in request.portfolio if isinstance(trade, FXForward))
    if (request.context.base_currency != "EUR" or request.market_configuration != "default"
            or not request.use_at_par_coupons_curves or len(forwards) != 1
            or not is_eur_usd_deliverable(forwards[0])
            or any(trade is not forwards[0] and not is_local_fixed(trade, "EUR")
                   for trade in request.portfolio)):
        return None
    role, _, _, spots = _selected_mappings(request)
    discount_role = role.objects["DiscountingCurves"]
    if discount_role.values.get("USD") != USD_DISCOUNT:
        return None
    if request.market_data_sources is not None and len(request.market_data_sources.paths) > 1:
        raise UnsupportedInputError(
            "ordered multi-file marketDataFile is not supported for the USD-IN-EUR physical market")
    if discount_role.values.get("EUR") != EUR_DISCOUNT:
        raise UnsupportedInputError("USD-IN-EUR physical market requires the selected EUR-EONIA discount")
    if spots != {PAIR: "FX/EUR/USD"}:
        raise UnsupportedInputError("USD-IN-EUR physical market requires the selected EUR/USD spot")
    forwarding_role = role.objects["IndexForwardingCurves"].values
    if any(forwarding_role.get(index) != ref for index, ref in PROJECTIONS.items()):
        raise UnsupportedInputError("USD-IN-EUR physical market requires its selected EUR and USD projections")
    native = resolve_pricing_configuration(request.market_config_file, "inccy").objects["DiscountingCurves"].values
    if native.get("USD") != USD_DOMESTIC or native.get("EUR") != EUR_DISCOUNT:
        raise UnsupportedInputError("USD-IN-EUR physical market lacks the verified inCcy bootstrap roles")

    _require_resettable_recipe(request)
    asof = request.context.asof
    spot_key = "FX/RATE/EUR/USD"
    quotes, duplicates = read_ore_market_quotes(request.market_data_file, asof, {spot_key})
    if spot_key in duplicates or quotes.get(spot_key, 0.) <= 0.:
        raise UnsupportedInputError(f"missing, invalid or duplicate raw FX spot {spot_key}")
    spot_ref = spots[PAIR]
    spot = CcsFxSpot(spot_ref, "EURUSD", spot_key, quotes[spot_key])
    sources = request.source_files
    if request.fixing_data_file is not None and request.fixing_selection is None:
        raise UnsupportedInputError("USD-IN-EUR fixing source is missing or is not a regular source file")
    curves, blockers, quote_hashes, residuals = _build_curve_closure(
        (EUR_DISCOUNT, USD_DOMESTIC, *PROJECTIONS.values(), USD_DISCOUNT),
        sources, asof, {}, {spot_ref: spot}, native, fixing_selection=request.fixing_selection,
    )
    if blockers:
        raise UnsupportedInputError("USD-IN-EUR source closure failed: " + "; ".join(
            f"{reference}: {reason}" for reference, reason in sorted(blockers.items())))

    references = {"EUR": EUR_DISCOUNT, "USD": USD_DISCOUNT}
    discounts = {currency: curves[ref] for currency, ref in references.items()}
    raw = {PAIR: spot.value}
    fx_asof = {PAIR: normalize_fx_spot(
        asof, PAIR, spot.value, resolve_fx_spot_convention(request.conventions_file, PAIR), discounts)}
    hashes = {key: sha256(path.read_bytes()).hexdigest() for key, path in sources.items()
              if key in {"curveConfigFile", "marketConfigFile", "conventionsFile", "marketDataFile", "fixingDataFile"}}
    provenance = {
        f"discount:{currency}": {
            "object_reference": reference, "curve_id": reference.rsplit("/", 1)[-1],
            "market_role": role.role, "object_source": discount_role.source_ids[currency],
            "source_sha256": hashes, "quote_key_sha256": quote_hashes[reference],
            "max_quote_residual": residuals[reference],
        }
        for currency, reference in references.items()
    }
    return BuiltMarket(asof, "EUR", discounts, {}, fx_asof, {}, provenance, fx_spots_raw=raw)
