"""Build the selected ORE pricing market for deterministic ordinary CCS reports."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.ore_exposure_market_types import (
    ExposureRoleMarket, OrdinaryCCSPricingMarket,
)
from ingot.adapters.ore_exposure_requirements import (
    portfolio_market_requirements, selected_pair_key,
)
from ingot.adapters.ore_exposure_selected_market import build_selected_exposure_market
from ingot.adapters.ore_fixing_selection import (
    fixing_controls_from_setup, select_fixing_source,
)
from ingot.adapters.ore_exposure_source import (
    resolve_common_source_files, resolve_currency_configuration_path,
)
from ingot.adapters.ore_market_selection import ROLES, resolve_pricing_configuration
from ingot.adapters.report_inputs.ore_request import read_ore_report_request


def assemble_ordinary_ccs_pricing_market(ore_xml: Path, *,
                                         trade_ids: tuple[str, ...] | None = None,
                                         paths: OreRunPaths | None = None) -> OrdinaryCCSPricingMarket:
    """Resolve only common raw inputs and the configured ``pricing`` market role.

    No simulation analytic, simulation configuration, or scenario market is
    required or read on this route.
    """
    entrypoint = Path(ore_xml).resolve()
    raw_entrypoint = entrypoint.read_bytes()
    root = ET.fromstring(raw_entrypoint)
    if root.tag != "ORE":
        raise ExposureMarketAssemblyError("ORE root is required")
    request = read_ore_report_request(root)
    active = set(request.active_by_name)
    if (not active & {"npv", "cashflow"}
            or (trade_ids is None and ("npv" not in active or not active <= {"npv", "cashflow"}))):
        raise ExposureMarketAssemblyError(
            "ordinary CCS pricing supports only active NPV and cashflow analytics")
    base = request.base_currency
    if not base:
        raise ExposureMarketAssemblyError("ordinary CCS NPV requires an explicit base currency")
    try:
        asof, _input_dir, source_files = resolve_common_source_files(entrypoint, root, paths=paths)
        setup = root.find("./Setup")
        if setup is None:
            raise ExposureMarketAssemblyError("one ORE Setup is required")
        imply_today, fixing_cutoff = fixing_controls_from_setup(setup)
        fixing_selection = select_fixing_source(
            source_files["fixingDataFile"], asof=asof,
            imply_today=imply_today, cutoff=fixing_cutoff)
        if resolve_currency_configuration_path(entrypoint, root, paths=paths) is not None:
            raise ExposureMarketAssemblyError(
                "ordinary CCS pricing does not yet verify currencyConfiguration semantics")
        market_blocks = root.findall("./Markets")
        if len(market_blocks) != 1:
            raise ExposureMarketAssemblyError("one ORE Markets block is required")
        selectors = {}
        for node in market_blocks[0]:
            role = node.get("name", "").strip()
            value = (node.text or "").strip()
            if (node.tag != "Parameter" or node.attrib != {"name": role}
                    or role not in ROLES or not value or role in selectors):
                raise ExposureMarketAssemblyError("ORE Markets selectors are malformed or ambiguous")
            selectors[role] = value
        pricing_selector = selectors.get("pricing")
        if not pricing_selector:
            raise ExposureMarketAssemblyError("ORE Markets pricing selector is required")
        pricing_role = resolve_pricing_configuration(
            source_files["marketConfigFile"], pricing_selector)
        requirements = portfolio_market_requirements(
            source_files["portfolioFile"], base, trade_ids=trade_ids)
        if requirements.kinds != frozenset({"Swap"}) or not requirements.cross_currency_swap:
            raise ExposureMarketAssemblyError(
                "ordinary CCS pricing requires an exclusively cross-currency Swap portfolio")
        selected = build_selected_exposure_market(
            source_files, asof, {"pricing": pricing_role}, requirements, ())
    except ExposureMarketAssemblyError:
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ArithmeticError) as exc:
        raise ExposureMarketAssemblyError(
            f"cannot build source-selected ordinary CCS pricing market: {exc}") from exc

    missing: list[str] = []
    discount: dict[str, object] = {}
    forwarding: dict[str, object] = {}
    spots: dict[str, float] = {}
    for currency in sorted(requirements.currencies):
        reference = pricing_role.objects["DiscountingCurves"].values.get(currency)
        if reference is None or reference not in selected.curves:
            missing.append(f"pricing:DiscountingCurves:{currency}:{reference or 'unmapped'}")
        else:
            discount[currency] = selected.curves[reference]
    for index in sorted(requirements.indexes):
        reference = pricing_role.objects["IndexForwardingCurves"].values.get(index)
        if reference is None or reference not in selected.curves:
            missing.append(f"pricing:IndexForwardingCurves:{index}:{reference or 'unmapped'}")
        else:
            forwarding[index] = selected.curves[reference]
    fx_map = pricing_role.objects["FxSpots"].values
    for pair in sorted(requirements.pairs):
        key = selected_pair_key(fx_map, pair)
        reference = fx_map.get(key) if key else None
        spot = selected.spots.get(reference) if reference else None
        if spot is None:
            missing.append(f"pricing:FxSpots:{pair}:{reference or 'unmapped'}")
        else:
            spots[key] = spot.value
    if missing:
        raise ExposureMarketAssemblyError(
            "ordinary CCS pricing selected market is incomplete: " + "; ".join(missing))

    role_market = ExposureRoleMarket(
        pricing_role, discount, forwarding, spots, {}, ())
    digests = {name: sha256(path.read_bytes()).hexdigest()
               for name, path in source_files.items()}
    digests["fixingDataFile"] = fixing_selection.source_sha256
    digests["oreXml"] = sha256(raw_entrypoint).hexdigest()
    return OrdinaryCCSPricingMarket(
        entrypoint=entrypoint, asof=asof, source_files=source_files,
        report_request=request, roles={"pricing": role_market},
        fixing_selection=fixing_selection,
        source_sha256=digests, curve_quote_key_sha256=selected.curve_quote_hashes,
        product_types=tuple(sorted(requirements.kinds)))


__all__ = ["assemble_ordinary_ccs_pricing_market"]
