"""Selected EUR-collateral discounting for a physical forward and EUR swaps."""
from hashlib import sha256
from xml.etree import ElementTree as ET

from ingot.adapters.ore_market_fixings import read_selected_fixings
from ingot.adapters.ore_market_snapshot import _selected_mappings
from ingot.adapters.risk_inputs.ore_cross_currency_curve import build_cross_currency_curve
from ingot.adapters.risk_inputs.ore_cross_currency_declarations import (
    validate_resettable_cross_currency_declarations,
)
from ingot.adapters.risk_inputs.ore_cross_currency_dependencies import (
    build_dependencies, load_quote_values,
)
from ingot.adapters.risk_inputs.ore_cross_currency_market import (
    _curve_nodes, _dependency_specs, _selected_curves,
)
from ingot.domain import FXForward, RunRequest, Swap
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _date, _source_calendar
from ingot.market_types import BuiltMarket
from ingot.sensitivity.coupon_mode import coupon_mode


def _mixed_book(request: RunRequest) -> bool:
    fx = [trade for trade in request.portfolio if isinstance(trade, FXForward)]
    if (len(fx) != 1 or request.context.base_currency != "EUR"
            or fx[0].settlement != "Physical" or fx[0].payment_date is not None
            or {fx[0].bought_currency, fx[0].sold_currency} != {"EUR", "USD"}
            or not 2 <= len(request.portfolio) <= 3):
        return False
    return all(isinstance(trade, Swap) and len(trade.legs) == 2
               and {leg.leg_type for leg in trade.legs} == {"fixed", "float"}
               and all(leg.currency == "EUR" and (leg.leg_type == "fixed"
                       or leg.index == "EUR-EURIBOR-6M") for leg in trade.legs)
               for trade in request.portfolio if trade is not fx[0])


def _fields(node, allowed):
    tags = [child.tag for child in node]
    if (node.attrib or len(set(tags)) != len(tags) or set(tags) - allowed
            or any(c.attrib or (len(c) and c.tag not in {"Segments", "Quotes"}) for c in node)):
        raise UnsupportedInputError(f"unsupported or duplicate field in selected {node.tag}")


def _convention(root, tag, identifier):
    matches = [n for n in root.findall(tag) if n.findtext("Id") == identifier]
    if len(matches) != 1:
        raise UnsupportedInputError(f"missing or ambiguous {tag} convention {identifier}")
    node = matches[0]
    _fields(node, {c.tag for c in node})
    return {c.tag: (c.text or "").strip() for c in node}


def _validate_recipe(request, target, discounts, forwards, role):
    node, fx, basis = target.node, target.fx, target.basis
    _fields(node, {"CurveId", "CurveDescription", "Currency", "DiscountCurve", "Segments",
                   "InterpolationVariable", "InterpolationMethod", "YieldCurveDayCounter", "Tolerance"})
    if (node.findtext("DiscountCurve") or node.findtext("InterpolationVariable") != "Discount"
            or node.findtext("InterpolationMethod") != "LogLinear"
            or node.findtext("YieldCurveDayCounter") != "A365"
            or float(node.findtext("Tolerance", "0")) != 1e-12):
        raise UnsupportedInputError("unsupported collateral curve interpolation or bootstrap settings")
    fields = {"Type", "Quotes", "Conventions", "DiscountCurve", "SpotRate"}
    for segment, expected in zip(node.findall("Segments/*"), (fx, basis), strict=True):
        _fields(segment, fields if expected is fx else fields | {
            "ProjectionCurveDomestic", "ProjectionCurveForeign"})
        quotes = segment.find("Quotes")
        if (segment.findtext("Type") != expected.kind or quotes.attrib
                or any(q.tag != "Quote" or q.attrib or len(q) for q in quotes)):
            raise UnsupportedInputError("expected mandatory FX points then resettable basis quotes")
    mapped = role.objects["IndexForwardingCurves"].values
    if any(not key.startswith("FXFWD/RATE/") for key in fx.quote_ids):
        raise UnsupportedInputError("mixed physical FX requires forward points, not outright prices")
    if (fx.discount_curve_id != discounts["EUR"] or fx.spot_rate_id != "FX/RATE/EUR/USD"
            or mapped.get("EUR-EURIBOR-3M") != f"Yield/EUR/{basis.projection_foreign_id}"
            or mapped.get("USD-LIBOR-3M") != f"Yield/USD/{basis.projection_domestic_id}"
            or not forwards or any(not q.endswith("M") for q in fx.quote_ids)
            or any(not q.endswith("Y") for q in basis.quote_ids)):
        raise UnsupportedInputError("unsupported FX basis projection, discount, spot or tenor")
    root = ET.parse(request.conventions_file)
    f = _convention(root, "FX", fx.convention_id)
    b = _convention(root, "CrossCurrencyBasis", basis.convention_id)
    if (f.get("SpotDays") != "0" or f.get("SpotRelative") != "true"
            or f.get("AdvanceCalendar", "").replace(" ", "") != "TARGET,US,UK"
            or f.get("Convention", "Following") != "Following"
            or float(f.get("PointsFactor", "0")) != 10000
            or not request.fx_spot_conventions
            or any(c.identifier != fx.convention_id for c in request.fx_spot_conventions.values())
            or b.get("FlatIndex") != "USD-LIBOR-3M" or b.get("SpreadIndex") != "EUR-EURIBOR-3M"
            or b.get("SettlementDays") != "2" or b.get("SettlementCalendar") != "TARGET,US,UK"
            or b.get("RollConvention") != "MF" or {"FlatTenor", "SpreadTenor"} & b.keys()):
        raise UnsupportedInputError("unsupported EUR/USD spot or resettable basis conventions")
    calendar = _source_calendar(f["AdvanceCalendar"])
    if calendar is None or not calendar.isBusinessDay(_date(request.context.asof)):
        raise UnsupportedInputError("mixed physical FX requires same-day spot settlement")
    validate_resettable_cross_currency_declarations(
        asof=_date(request.context.asof), fx_segment=fx, basis_segment=basis,
        fx_fields=f, basis_fields=b)
    return f, b


def build_mixed_fx_basis_market(request: RunRequest) -> BuiltMarket | None:
    """Reuse the configured helper kernels without creating sensitivity nodes."""
    if not _mixed_book(request):
        return None
    role, discounts, forwards, spots = _selected_mappings(request)
    nodes = _curve_nodes(ET.parse(request.curve_config_file))
    usd = nodes.get(discounts["USD"])
    if usd is None or usd.find("Segments/CrossCurrency") is None:
        return None
    pair = ("EUR", "USD")
    if (spots != {pair: "FX/EUR/USD"} or not request.use_at_par_coupons_curves
            or not request.use_at_par_coupons_trades
            or request.curve_config_override_file or request.market_data_sources
            or request.fixing_data_sources or request.portfolio_sources
            or request.fixing_cutoff or request.imply_todays_fixings):
        raise UnsupportedInputError("unsupported mixed physical FX market sources or fixing policy")
    targets = _selected_curves(discounts, nodes)
    if len(targets) != 1 or targets[0].currency != "USD":
        raise UnsupportedInputError("mixed physical FX requires a single USD basis curve")
    target = targets[0]
    fx, basis = target.fx, target.basis
    f, b = _validate_recipe(request, target, discounts, forwards, role)
    specs = _dependency_specs(request, (fx, basis), set(forwards.values()))
    for key, spec in specs.items():
        kinds = tuple(s.segment_type for s in spec.helper_segments)
        if key in {basis.projection_domestic_id, basis.projection_foreign_id}:
            expected = ("Deposit", "FRA", "Swap")
        elif key in forwards.values():
            expected = ("Deposit", "Swap")
        else:
            expected = ("Deposit", "OIS")
        if (kinds != expected or spec.index_overrides or spec.discount_curve_id not in specs
                or specs[spec.discount_curve_id].currency != spec.currency
                or (key in forwards.values() and spec.currency != "EUR")
                or (spec.currency == "EUR" and spec.discount_curve_id != discounts["EUR"])):
            raise UnsupportedInputError("unsupported mixed physical FX curve dependency")
    ids = {q.quote_id for spec in specs.values() for q in spec.quote_specs}
    ids.update((*fx.quote_ids, *basis.quote_ids, fx.spot_rate_id))
    snapshot = load_quote_values(request, ids, discounts, role, specs)
    quotes, asof = snapshot.quote_values, request.context.asof
    fixings = read_selected_fixings(request)
    if any(day == asof and index in {"EUR-EURIBOR-3M", "USD-LIBOR-3M", "EUR-EURIBOR-6M"}
           for index, day in fixings.fixings):
        raise UnsupportedInputError("same-day projection fixings are outside the mixed FX bootstrap")
    with coupon_mode(request.use_at_par_coupons_curves):
        curves, _ = build_dependencies(asof, specs, quotes)
        curve, short, long = build_cross_currency_curve(
            asof=asof, curve_id=target.curve_id, curve_currency=target.currency,
            fx_segment=fx, basis_segment=basis, fx_fields=f, basis_fields=b,
            quote_values=quotes, curve_currencies={k: s.currency for k, s in specs.items()},
            dependencies=curves, index_overrides={k: s.index_overrides for k, s in specs.items()},
            day_counter_name="A365",
            extrapolate=False, fixing_selection=fixings)
    curves[target.curve_id] = curve
    for label, value in snapshot.source_sha256.items():
        if sha256(getattr(request, label).read_bytes()).hexdigest() != value:
            raise UnsupportedInputError(f"mixed FX source changed during build: {label}")
    request.validate_sources_current()
    provenance = {
        f"{kind}:{name}": {"curve_id": key, "market_role": role.role,
                           "selected_configuration": role.selected_configuration,
                           "source_sha256": snapshot.source_sha256}
        for kind, mapping in (("discount", discounts), ("forward", forwards))
        for name, key in mapping.items()
    }
    provenance["discount:USD"].update(
        quote_ids=tuple(sorted(quotes)), dependency_curve_ids=tuple(sorted(specs)),
        fx_pillars=short, basis_pillars=long, spot_quote_id=fx.spot_rate_id)
    # The admitted convention settles today, so spot needs no date conversion.
    spot = {pair: quotes[fx.spot_rate_id]}
    return BuiltMarket(asof, request.context.base_currency,
                       {ccy: curves[key] for ccy, key in discounts.items()},
                       {index: curves[key] for index, key in forwards.items()},
                       spot, fixings.fixings, provenance, fx_spots_raw=spot)
