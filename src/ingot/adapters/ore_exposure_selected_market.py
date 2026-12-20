"""Source role-driven market closure using verified configured curve recipes."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.direct_zero import build_selected_direct_zero_curve
from ingot.adapters.market_inputs.exposure_ccs_curve_closure import (
    _build_curve_closure, _validate_selected_curve_roles,
)
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot, _market_quotes
from ingot.adapters.market_inputs.exposure_ccs_yield_types import SelectedHelperCurrencyUse
from ingot.adapters.market_inputs.exposure_fx_dependencies import (
    selected_fx_smile_curve_references,
)
from ingot.adapters.market_inputs.exposure_fx_curve_helpers import (
    selected_fx_forward_known_currencies, selected_native_discount_references,
)
from ingot.adapters.market_inputs.ore_helper_fixings import fixing_policy_request
from ingot.market_builders.compounded_tenor_basis_curve import build_compounded_tenor_basis_curve
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.ore_exposure_requirements import ExposurePortfolioRequirements, selected_pair_key
from ingot.errors import UnsupportedInputError


@dataclass(slots=True)
class SelectedExposureMarket:
    curves: Mapping[str, ql.YieldTermStructure]
    spots: Mapping[str, CcsFxSpot]
    curve_quote_hashes: Mapping[str, str]
    blockers: Mapping[str, str]
    curve_quote_evidence: Mapping[str, tuple[str, float]]


def _selected_spots(roles, paths, asof, refs, required_pairs):
    """Bind spot quote keys from selected roles and selected curve dependencies."""
    config = ET.parse(paths["curveConfigFile"]).getroot()
    selected_ids = {r.rsplit("/", 1)[-1] for r in refs}
    dependencies = set()
    for node in config.findall("./YieldCurves/YieldCurve"):
        if node.findtext("CurveId") not in selected_ids:
            continue
        for segment in node.findall("./Segments/CrossCurrency"):
            quote_id = (segment.findtext("SpotRate") or "").strip()
            parts = quote_id.split("/")
            if len(parts) == 4 and parts[:2] == ["FX", "RATE"]:
                dependencies.add("".join(parts[2:]))
    selected = {}
    for role in roles.values():
        mapping = role.objects["FxSpots"].values
        for pair in required_pairs | dependencies:
            key = selected_pair_key(mapping, pair)
            if key is None:
                continue
            reference = mapping[key]
            parts = reference.split("/")
            if len(parts) != 3 or parts[0] != "FX" or "".join(parts[1:]) != key:
                raise ExposureMarketAssemblyError(f"invalid selected FX spot reference {reference!r}")
            quote_id = f"FX/RATE/{parts[1]}/{parts[2]}"
            selected[reference] = (key, quote_id)
    quotes = _market_quotes(paths["marketDataFile"], asof,
                            {quote_id for _, quote_id in selected.values()})
    return {reference: CcsFxSpot(reference, pair, quote_id, quotes[quote_id])
            for reference, (pair, quote_id) in selected.items()}


def build_selected_exposure_market(paths, asof, roles, requirements: ExposurePortfolioRequirements,
                                   report_columns, *, include_simulation_index_curves=False,
                                   fixing_selection=None,
                                   use_ore_brent=True,
                                   currency_use_sink: list[SelectedHelperCurrencyUse] | None = None,
                                   dependency_sink: dict[str, tuple[str, ...]] | None = None):
    """Read source mappings; the assembly itself never assumes a currency pair."""
    refs = {
        reference
        for role_name, role in roles.items()
        for section, required_keys in (("DiscountingCurves", requirements.currencies),
                                       ("IndexForwardingCurves", requirements.indexes))
        for key, reference in role.objects[section].values.items()
        if (role_name != "simulation" or include_simulation_index_curves
            or requirements.cross_currency_swap or key in required_keys)
    }
    config = ET.parse(paths["curveConfigFile"]).getroot()
    _validate_selected_curve_roles(config, roles, tuple(sorted(refs)))
    if "CapFloor" in requirements.kinds:
        # Resolve independent stripping yield dependencies from the selected
        # cap/floor index, not the trade's collateral discount curve.
        from ingot.adapters.ore_capfloor_vol import capfloor_stripping_discount_reference
        for trade in ET.parse(paths["portfolioFile"]).getroot().findall("./Trade"):
            if trade.findtext("TradeType") != "CapFloor":
                continue
            leg = trade.find("./CapFloorData/LegData")
            currency = (leg.findtext("Currency") or "").strip()
            index = (leg.findtext("./FloatingLegData/Index") or "").strip()
            ref = roles["pricing"].objects["CapFloorVolatilities"].values.get(currency, "")
            nodes = [node for node in config.findall("./CapFloorVolatilities/CapFloorVolatility")
                     if node.findtext("CurveId") == ref.rsplit("/", 1)[-1]]
            if len(nodes) != 1 or nodes[0].findtext("IborIndex") != index:
                raise ExposureMarketAssemblyError("selected cap/floor volatility/stripping dependency differs")
            refs.add(capfloor_stripping_discount_reference(config, nodes[0], currency))
    report_refs = {ref for role, _, ref in report_columns if role in {"discount", "index"}}
    definitions = {node.findtext("CurveId"): node.findtext("Currency")
                   for node in config.findall("./YieldCurves/YieldCurve")}
    # A selected cross-currency discount curve may depend on an unreferenced
    # projection curve (for example GBP3M) in addition to mapped discount and
    # index curves. Include these source-declared dependencies before the
    # topological curve closure runs.
    pending = list(refs)
    seen = set()
    while pending:
        reference = pending.pop()
        if reference in seen:
            continue
        seen.add(reference)
        curve_id = reference.rsplit("/", 1)[-1]
        nodes = [node for node in config.findall("./YieldCurves/YieldCurve")
                 if node.findtext("CurveId") == curve_id]
        if len(nodes) != 1:
            continue
        for segment in nodes[0].findall("./Segments/CrossCurrency"):
            dependency_ids = {
                (segment.findtext(name) or "").strip()
                for name in ("DiscountCurve", "ProjectionCurveDomestic", "ProjectionCurveForeign")
            }
            for dependency_id in dependency_ids - {"", curve_id}:
                dependency_currency = definitions.get(dependency_id)
                if not dependency_currency:
                    continue
                dependency = f"Yield/{dependency_currency}/{dependency_id}"
                if dependency not in refs:
                    refs.add(dependency)
                    pending.append(dependency)
        for segment in nodes[0].findall("./Segments/IborFallback"):
            dependency = (segment.findtext("./RfrCurve") or "").strip()
            parts = dependency.split("/")
            if (len(parts) == 3 and parts[0] == "Yield" and parts[2] != curve_id
                    and dependency not in refs):
                refs.add(dependency)
                pending.append(dependency)
    for reference in report_refs:
        parts = reference.split("/")
        if len(parts) != 3 or parts[0] != "Yield" or definitions.get(parts[2]) != parts[1]:
            raise ExposureMarketAssemblyError(f"invalid selected report curve reference {reference!r}")
    refs.update(report_refs)
    # ORE's inCcy configuration may select source curves absent from the
    # pricing role. Resolve only the known currencies requiring their fallback.
    if "FxOption" in requirements.kinds and "pricing" in roles:
        refs.update(selected_fx_smile_curve_references(
            config, roles["pricing"], requirements.option_pairs))
    known_currencies = selected_fx_forward_known_currencies(config, refs)
    native_discount_refs = (selected_native_discount_references(
        roles, paths["marketConfigFile"], set(known_currencies), config_root=config)
        if known_currencies and "pricing" in roles else {})
    refs.update(native_discount_refs.values())
    # The legacy multi-payment-period tenor basis helper remains a strictly
    # bounded source recipe. Keep its dependency identities together if selected.
    # The generic role closure handles other currencies and configurations.
    existing, evidence = {}, {}
    if {"EquityForward", "EquityOption"} & requirements.kinds:
        # The first mixed-equity route proves explicit direct-zero discount
        # inputs. Reuse the same selected ORE builder as ordinary equity.
        role = roles["pricing"]
        mapping = role.objects["DiscountingCurves"]
        for currency in sorted(requirements.currencies):
            direct = build_selected_direct_zero_curve(
                asof=asof, market_role=role, object_section="DiscountingCurves",
                market_key=currency, curve_config_file=paths["curveConfigFile"],
                conventions_file=paths["conventionsFile"], market_file=paths["marketDataFile"])
            existing[mapping.values[currency]] = direct.result.curve
    # Compounded tenor-basis projection curves declare their pay, receive and
    # discount dependencies in the selected recipe. Build those dependencies
    # with the ordinary helper path, then pass the selected objects to the
    # generic basis builder. No curve ID or currency is special-cased here.
    request = fixing_policy_request(
        fixing_selection, curve_config_file=paths["curveConfigFile"],
        conventions_file=paths["conventionsFile"],
        fixing_data_file=paths.get("fixingDataFile"))
    spots = _selected_spots(roles, paths, asof, refs, set(requirements.pairs))
    basis_refs = []
    for reference in sorted(refs):
        curve_id = reference.rsplit("/", 1)[-1]
        nodes = [node for node in config.findall("./YieldCurves/YieldCurve")
                 if node.findtext("./CurveId") == curve_id]
        if len(nodes) == 1 and any(
            segment.findtext("./Type") == "Tenor Basis Swap"
            for segment in nodes[0].findall("./Segments/*")
        ):
            basis_refs.append(reference)
    basis_specs = []
    for reference in basis_refs:
        curve_id = reference.rsplit("/", 1)[-1]
        try:
            spec = resolve_curve_specs(request, {curve_id})[curve_id]
        except (UnsupportedInputError, ValueError, KeyError, TypeError):
            # Keep unsupported optional role curves as ordinary closure
            # blockers. They must not prevent unrelated, explicitly selected
            # pricing dependencies (e.g. FX option curves) from being built.
            continue
        if any(segment.segment_type == "Tenor Basis Swap" and segment.tenor_basis is not None
               and segment.tenor_basis.subperiod_coupon_type.casefold() == "compounding"
               and segment.projection_curve_pay == spec.curve_id
               and segment.projection_curve_receive is not None
               for segment in spec.helper_segments):
            basis_specs.append((reference, spec))
    if basis_specs:
        targets = {reference: spec for reference, spec in basis_specs}
        ordinary_refs = tuple(sorted(ref for ref in refs if ref not in targets))
        curves, blockers, hashes, residuals = _build_curve_closure(
            ordinary_refs, paths, asof, existing, spots, native_discount_refs,
            fixing_selection=fixing_selection, currency_use_sink=currency_use_sink,
            dependency_sink=dependency_sink)
        pending = dict(targets)
        while pending:
            progressed = False
            for target_ref, target_spec in tuple(pending.items()):
                target_segment = next(s for s in target_spec.helper_segments
                                      if s.segment_type == "Tenor Basis Swap")
                dependency_ids = {target_segment.projection_curve_receive}
                if target_spec.discount_curve_id:
                    dependency_ids.add(target_spec.discount_curve_id)
                if (None in dependency_ids or target_spec.curve_id in dependency_ids
                        or target_segment.projection_curve_receive == target_spec.curve_id):
                    blockers[target_ref] = "selected compounded basis dependencies are incomplete"
                    pending.pop(target_ref)
                    progressed = True
                    continue
                dependency_refs = {ref.rsplit("/", 1)[-1]: ref for ref in refs
                                   if ref.rsplit("/", 1)[-1] in dependency_ids}
                dep_curves = {curve_id: curves[reference]
                              for curve_id, reference in dependency_refs.items()
                              if reference in curves}
                if set(dep_curves) != dependency_ids:
                    continue
                quote_ids = {item.quote_id for item in target_spec.quote_specs}
                curve, pillars = build_compounded_tenor_basis_curve(
                    asof, target_spec,
                    _market_quotes(paths["marketDataFile"], asof, quote_ids,
                                   signed=frozenset(quote_ids)), dep_curves,
                    use_ore_brent=use_ore_brent)
                if currency_use_sink is not None:
                    from ingot.adapters.market_inputs.ore_helper_curve import (
                        _selected_helper_currency_uses,
                    )
                    currency_use_sink.extend(_selected_helper_currency_uses(
                        target_spec, pillars, paths["curveConfigFile"], paths["conventionsFile"]))
                curves[target_ref] = curve
                if dependency_sink is not None:
                    dependency_sink[target_ref] = tuple(sorted(dependency_refs.values()))
                hashes[target_ref] = sha256(
                    "\n".join(p.quote_key for p in pillars).encode()).hexdigest()
                residuals[target_ref] = max(abs(p.residual) for p in pillars)
                blockers.pop(target_ref, None)
                pending.pop(target_ref)
                progressed = True
            if not progressed:
                for target_ref in pending:
                    blockers[target_ref] = "selected compounded basis dependency curve did not build"
                break
    else:
        curves, blockers, hashes, residuals = _build_curve_closure(
            tuple(sorted(refs)), paths, asof, existing, spots, native_discount_refs,
            fixing_selection=fixing_selection, currency_use_sink=currency_use_sink,
            dependency_sink=dependency_sink)
    # FX/BFRR discount targets can depend on a selected inCcy curve whose own
    # source recipe contains a compounded tenor-basis segment. Build that
    # selected basis dependency first, then retry only cross-currency targets.
    cross_currency_refs = set()
    for node in config.findall("./YieldCurves/YieldCurve"):
        curve_id = (node.findtext("./CurveId") or "").strip()
        reference = f"Yield/{(node.findtext('./Currency') or '').strip().upper()}/{curve_id}"
        if (curve_id and reference in refs
                and node.findall("./Segments/CrossCurrency")):
            cross_currency_refs.add(reference)
    retry_targets = cross_currency_refs.difference(curves)
    if retry_targets:
        retry_refs = tuple(sorted(retry_targets | curves.keys()))
        retry_curves, retry_blockers, retry_hashes, retry_residuals = _build_curve_closure(
            retry_refs, paths, asof, curves, spots, native_discount_refs,
            fixing_selection=fixing_selection, currency_use_sink=currency_use_sink,
            dependency_sink=dependency_sink)
        curves.update(retry_curves)
        blockers.update(retry_blockers)
        for reference in retry_curves:
            blockers.pop(reference, None)
        hashes.update(retry_hashes)
        residuals.update(retry_residuals)
    # Include configured dependency references selected by the active role.
    refs.update(existing)
    for reference, digest in hashes.items():
        curve_id = reference.rsplit("/", 1)[-1]
        if curve_id in evidence and evidence[curve_id] != digest:
            raise ExposureMarketAssemblyError(f"ambiguous selected curve id {curve_id}")
        evidence[curve_id] = digest
    by_reference = {reference: (digest, residuals[reference]) for reference, digest in hashes.items()}
    return SelectedExposureMarket(curves, spots, evidence, blockers, by_reference)
