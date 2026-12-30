"""Selected discount/inflation market closure for zero-coupon CPI redemptions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.market_inputs.exposure_ccs_curve_closure import _build_curve_closure
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import _read_quotes
from ingot.adapters.market_inputs.ore_inflation_curve import (
    calibrate_ore_inflation_curve, resolve_inflation_definition,
)
from ingot.adapters.market_inputs.ore_inflation_market import (
    _mapping, _nominal_references, _parameters, _typed_curve,
)
from ingot.adapters.ore_swap_portfolio import _date, _text, parse_global_fixings
from ingot.adapters.ore_trade_input import _use_at_par_coupons_curves
from ingot.adapters.product_inputs.ore_zero_coupon_cpi import read_ore_zero_coupon_cpi_trades
from ingot.adapters.source_binding import bind_source_file
from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.domain.validation import _currency
from ingot.errors import UnsupportedInputError
from ingot.products.zero_coupon_cpi import ZeroCouponCpiContract, ZeroCouponCpiMarket


@dataclass(frozen=True, slots=True)
class SourceZeroCouponCpiTrade:
    contract: ZeroCouponCpiContract
    market: ZeroCouponCpiMarket


def build_source_zero_coupon_cpi_trades(
    ore_xml: Path, *, trade_ids: tuple[str, ...],
    expected_entry_sha256: str | None = None, expected_portfolio_sha256: str | None = None,
) -> tuple[SourceZeroCouponCpiTrade, ...]:
    """Build only explicitly selected discount and ZC inflation curve roles."""
    run = bind_source_file(Path(ore_xml), "ORE zero-coupon CPI entrypoint")
    if expected_entry_sha256 is not None and expected_entry_sha256 != run.sha256:
        raise UnsupportedInputError("zero-coupon CPI entrypoint changed during resolution")
    root = ET.fromstring(run.contents)
    if root.tag != "ORE":
        raise UnsupportedInputError("zero-coupon CPI needs an ORE entrypoint")
    setup_node = root.find("Setup")
    setup = _parameters(setup_node)
    if not _use_at_par_coupons_curves(setup_node):
        raise UnsupportedInputError("zero-coupon CPI source curve coupon policy is unsupported")
    asof = _date(setup["asofDate"])
    input_dir = OreRunPaths.bind(run.path, root).input_dir
    required = ("curveConfigFile", "conventionsFile", "marketDataFile", "fixingDataFile",
                "marketConfigFile", "pricingEnginesFile", "portfolioFile")
    sources = {key: bind_source_file(input_dir / setup[key], key) for key in required}
    if expected_portfolio_sha256 is not None and expected_portfolio_sha256 != sources["portfolioFile"].sha256:
        raise UnsupportedInputError("zero-coupon CPI portfolio changed during resolution")
    configured = {key: ET.fromstring(sources[key].contents) for key in
                  ("curveConfigFile", "conventionsFile", "marketConfigFile", "pricingEnginesFile")}
    engines = [node for node in configured["pricingEnginesFile"].findall("./Product")
               if node.get("type") == "Swap"]
    if (len(engines) != 1 or engines[0].findtext("Model") != "DiscountedCashflows"
            or engines[0].findtext("Engine") != "DiscountingSwapEngine"
            or engines[0].findall("./ModelParameters/*")):
        raise UnsupportedInputError("zero-coupon CPI needs the selected discounted-cashflow swap engine")
    npv = root.find("./Analytics/Analytic[@type='npv']")
    base_currency = _parameters(npv).get("baseCurrency")
    if not base_currency:
        raise UnsupportedInputError("zero-coupon CPI NPV base currency is required")
    base_currency = _currency(base_currency, "source NPV base currency")
    selected = _parameters(root.find("Markets")).get("pricing")
    if not selected:
        raise UnsupportedInputError("zero-coupon CPI pricing market selector is required")
    market_config = configured["marketConfigFile"]
    discounts = _mapping(market_config, selected, "DiscountingCurves", "DiscountingCurve", "currency")
    inflation = _mapping(market_config, selected, "ZeroInflationIndexCurves",
                         "ZeroInflationIndexCurve", "name")
    fx_mapping = _mapping(market_config, selected, "FxSpots", "FxSpot", "pair")
    spot_ids = {}
    for pair, reference in fx_mapping.items():
        fields = reference.split("/")
        if len(fields) != 3 or fields[0] != "FX" or "".join(fields[1:]) != pair:
            raise UnsupportedInputError("zero-coupon CPI FX spot reference orientation mismatch")
        # ORE's FX market quote key uses the selected reference's reverse order.
        spot_ids[reference] = "FX/RATE/" + "/".join(reversed(fields[1:]))
    contracts = read_ore_zero_coupon_cpi_trades(sources["portfolioFile"].contents, trade_ids=trade_ids)
    curve_config = configured["curveConfigFile"]
    selector_refs: dict[str, tuple[str, str]] = {}
    refs = set()
    selected_inflation = {}
    for contract in contracts:
        try:
            discount_ref = discounts[contract.currency]
            inflation_ref = inflation[contract.index_name]
        except KeyError as exc:
            raise UnsupportedInputError(f"missing selected zero-coupon CPI market role: {exc}") from exc
        if (discount_ref.split("/")[:2] != ["Yield", contract.currency]
                or inflation_ref.split("/")[1:2] != [contract.index_name]):
            raise UnsupportedInputError("selected zero-coupon CPI market reference mismatch")
        if inflation_ref in selected_inflation and selected_inflation[inflation_ref] != "ZC":
            raise UnsupportedInputError("zero-coupon CPI inflation reference kind mismatch")
        nominal_ref = _text(resolve_inflation_definition(curve_config, inflation_ref), "NominalTermStructure")
        refs.update((discount_ref, nominal_ref))
        selected_inflation[inflation_ref] = "ZC"
        selector_refs[contract.trade_id] = (discount_ref, inflation_ref)
    references = _nominal_references(curve_config, refs)
    source_paths = {key: value.path for key, value in sources.items()}
    definitions = {node.findtext("CurveId"): node
                   for node in curve_config.findall("./YieldCurves/YieldCurve")}
    needed_spots = set()
    for contract in contracts:
        if contract.currency != base_currency:
            expected_ref = f"FX/{contract.currency}/{base_currency}"
            matches = [ref for ref in fx_mapping.values() if ref == expected_ref]
            if len(matches) != 1:
                raise UnsupportedInputError("zero-coupon CPI needs the explicit source local/base FX orientation")
            needed_spots.add(matches[0])
    # The verified native source uses local nominal curves. Do not reuse the
    # reporting-FX quote orientation as a cross-currency bootstrap input.
    for reference in references:
        if definitions[reference.split("/")[-1]].findall(".//SpotRate"):
            raise UnsupportedInputError("zero-coupon CPI cross-currency nominal dependencies are unverified")
    quote_values = _read_quotes(sources["marketDataFile"].path, asof,
                                {spot_ids[ref] for ref in needed_spots}, set())
    spots = {ref: CcsFxSpot(ref, "".join(ref.split("/")[1:]), spot_ids[ref], quote_values[spot_ids[ref]])
             for ref in needed_spots}
    nominal_ql, blockers, _, _ = _build_curve_closure(
        references, source_paths, asof, {}, spots, config_root=curve_config)
    if blockers or set(nominal_ql) != set(references):
        raise UnsupportedInputError(f"selected zero-coupon CPI nominal closure incomplete: {blockers}")
    hashes = {"ore_xml": run.sha256, **{key: value.sha256 for key, value in sources.items()}}
    provenance = sha256(repr(sorted(hashes.items())).encode()).hexdigest()
    nominal = {reference: _typed_curve(reference, curve, provenance)
               for reference, curve in nominal_ql.items()}
    history = parse_global_fixings(sources["fixingDataFile"].contents.decode("utf-8"))
    calibrated = {
        reference: calibrate_ore_inflation_curve(
            reference=reference, kind="ZC", configuration=curve_config,
            conventions=configured["conventionsFile"], asof=asof,
            market_file=sources["marketDataFile"].path, fixings=history,
            nominal_curves=nominal, provenance=provenance)
        for reference in selected_inflation
    }
    result = []
    for contract in contracts:
        discount_ref, inflation_ref = selector_refs[contract.trade_id]
        discount_curve = nominal[discount_ref]
        inflation_curve = calibrated[inflation_ref].curve
        if contract.currency == base_currency:
            fx = 1.0
        else:
            spot_ref = f"FX/{contract.currency}/{base_currency}"
            fx = 1.0 / spots[spot_ref].value
        market = ZeroCouponCpiMarket(asof, discount_curve, inflation_curve, fx, base_currency)
        result.append(SourceZeroCouponCpiTrade(contract, market))
    if (bind_source_file(run.path, "ORE zero-coupon CPI entrypoint") != run
            or any(bind_source_file(value.path, key) != value for key, value in sources.items())):
        raise UnsupportedInputError("zero-coupon CPI source inputs changed during market construction")
    return tuple(result)
