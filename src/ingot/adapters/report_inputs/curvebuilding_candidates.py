"""Verified curve recipe selection and raw discount-factor sampling."""
from __future__ import annotations

from datetime import date
from math import isfinite
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_eur_swap_curves import EurSwapMarketSources, build_eur_swap_curve_closure
from ingot.adapters.market_inputs.exposure_eur import ExposureEurSources, build_exposure_eur_closure
from ingot.adapters.market_inputs.exposure_usd import ExposureUsdSources, build_exposure_usd_closure
from ingot.adapters.market_inputs.exposure_usd6m import build_exposure_usd6m_closure
from ingot.adapters.market_inputs.exposure_usd_in_eur import (
    ExposureUsdInEurSources,
    build_exposure_usd_in_eur_closure,
)
from ingot.adapters.market_inputs.curvebuilding_raw import CurveBuildingRawSources, build_curvebuilding_raw_curves
from ingot.adapters.market_inputs.curvebuilding_raw_contracts import CurveBuildingRawError
from ingot.adapters.market_inputs.curvebuilding_raw_secondary import (
    CurveBuildingSecondarySources,
    build_curvebuilding_secondary_curves,
)
from ingot.adapters.report_inputs.curvebuilding_source_contracts import (
    _curve_nodes,
    _normal_form,
    _reference,
)
from ingot.adapters.report_inputs.curvebuilding_source_candidates import (
    build_missing_candidates,
    discount_ratio_references as _discount_ratio_references,
    is_bma_curve as _is_bma_curve,
    ratio_cross_currency_ids as _ratio_cross_currency_ids,
    secondary_dependency_ids as _secondary_dependency_ids,
    supports_ccs_source_recipe,
)
from ingot.market_builders.curve_nodes import build_discount_ratio_curve
from ingot.ore_definitions.curves import UnsupportedCurvesReport
from ingot.market_types import ResolvedMarketRole

def _curve_from_snapshot(snapshot) -> ql.YieldTermStructure:
    if not snapshot.curve_id or snapshot.day_counter != "A365F" or not snapshot.knots:
        raise UnsupportedCurvesReport("selected EUR projection snapshot has an unexpected identity")
    curve = ql.DiscountCurve(
        [ql.Date(day.day, day.month, day.year) for day, _ in snapshot.knots],
        [float(value) for _, value in snapshot.knots],
        ql.Actual365Fixed(),
    )
    curve.enableExtrapolation()
    return curve


def _resolved_curve_ids(role: ResolvedMarketRole) -> set[str]:
    result = set()
    for section in ("DiscountingCurves", "IndexForwardingCurves"):
        for reference in role.objects[section].values.values():
            parsed = _reference(reference)
            if parsed is not None:
                result.add(parsed[1])
    return result

def _verified_candidates(
    selected: tuple[tuple[str, str, str], ...],
    curve_config: Mapping[str, ET.Element],
    builder_config: Mapping[str, ET.Element],
    builder_curve_config_path: Path,
    conventions_path: Path,
    market_data_path: Path,
    market_config_path: Path,
    pricing_role: ResolvedMarketRole,
    asof: date,
    actual_curve_config_path: Path,
    fixings_path: Path | None = None,
) -> tuple[
    dict[str, ql.YieldTermStructure], dict[str, str], tuple[tuple[str, str], ...],
    tuple[tuple[str, int, float], ...],
]:
    supported_ids = {
        "EUR1D", "EUR3M", "USD1D", "USD3M", "USD6M", "USD-IN-EUR",
        "GBP1D", "GBP3M", "GBP6M", "CHF1D", "CHF3M", "CHF6M", "JPY1D", "JPY6M",
    }
    cross_ids = _ratio_cross_currency_ids(curve_config)
    role_curve_ids = _resolved_curve_ids(pricing_role)
    wanted: dict[str, str] = {}
    blockers: dict[str, str] = {}
    ratio_dependencies: dict[str, tuple[str, str, str]] = {}
    secondary_ids: dict[str, str] = {}
    source_curve_ids: dict[str, str] = {}
    direct_zero_ids: dict[str, str] = {}
    quote_residuals: dict[str, tuple[int, float]] = {}
    euribor_reference = pricing_role.objects["IndexForwardingCurves"].values.get(
        "EUR-EURIBOR-6M")
    euribor_curve_id = None
    if euribor_reference:
        parsed_euribor = _reference(euribor_reference)
        if parsed_euribor is not None and parsed_euribor[0] == "EUR":
            euribor_curve_id = parsed_euribor[1]
            supported_ids.add(euribor_curve_id)
    for _, name, reference in selected:
        parsed = _reference(reference)
        if parsed is None:
            blockers[reference] = "only direct Yield/<currency>/<curveId> sources are supported"
            continue
        currency, curve_id = parsed
        actual = curve_config.get(curve_id)
        baseline = builder_config.get(curve_id)
        if actual is None:
            blockers[reference] = "selected curve is absent from the raw curve configuration"
            continue
        if (actual.findtext("Currency") or "").strip() != currency:
            blockers[reference] = "selected currency differs from raw YieldCurve currency"
            continue
        ratio_refs = _discount_ratio_references(actual)
        if ratio_refs is not None:
            ratio_dependencies[reference] = ratio_refs
            wanted[reference] = curve_id
            continue
        if actual.findall("./Segments/CrossCurrency") and curve_id in cross_ids:
            required_roles = {
                (segment.findtext(field) or "").strip()
                for segment in actual.findall("./Segments/CrossCurrency")
                for field in ("DiscountCurve", "ProjectionCurveDomestic", "ProjectionCurveForeign")
                if (segment.findtext(field) or "").strip()
            }
            unresolved = sorted(required_roles - role_curve_ids)
            if unresolved:
                blockers[reference] = (
                    "cross-currency segment requires unresolved discount/index curve roles: "
                    + ", ".join(unresolved)
                )
            else:
                # The raw builder performs the complete supported recipe and
                # convention checks before it uses these source quotes.
                wanted[reference] = curve_id
            continue
        if actual.findall("./Segments/CrossCurrency"):
            required_roles = {
                (segment.findtext(field) or "").strip()
                for segment in actual.findall("./Segments/CrossCurrency")
                for field in ("DiscountCurve", "ProjectionCurveDomestic", "ProjectionCurveForeign")
                if (segment.findtext(field) or "").strip()
            }
            unresolved = sorted(required_roles - role_curve_ids)
            if unresolved:
                blockers[reference] = (
                    "cross-currency segment requires unresolved discount/index curve roles: "
                    + ", ".join(unresolved)
                )
            else:
                source_curve_ids[reference] = curve_id
                wanted[reference] = curve_id
            continue
        direct = actual.findall("./Segments/Direct")
        if (len(direct) == 1 and len(actual.findall("./Segments/*")) == 1
                and (direct[0].findtext("Type") or "").strip() == "Zero"):
            direct_zero_ids[reference] = curve_id
            wanted[reference] = curve_id
            continue
        if baseline is None or _normal_form(actual) != _normal_form(baseline):
            if supports_ccs_source_recipe(actual):
                source_curve_ids[reference] = curve_id
                wanted[reference] = curve_id
            else:
                blockers[reference] = (
                    "raw and verified builder curve definitions differ"
                    if baseline is not None
                    else "raw and verified builder curve definitions must both exist"
                )
            continue
        secondary_dependencies = _secondary_dependency_ids(actual)
        if secondary_dependencies is not None:
            secondary_ids[reference] = curve_id
            wanted[reference] = curve_id
            continue
        if curve_id not in supported_ids:
            if supports_ccs_source_recipe(actual):
                source_curve_ids[reference] = curve_id
                wanted[reference] = curve_id
            else:
                blockers[reference] = "no verified Python builder exists for this curve recipe"
            continue
        wanted[reference] = curve_id

    candidates: dict[str, ql.YieldTermStructure] = {}
    sources = ExposureUsdSources(
        builder_curve_config_path, conventions_path, market_data_path, asof
    )
    wanted_ids = set(wanted.values())
    raw_curve_ids = wanted_ids & {
        "GBP1D", "GBP3M", "GBP6M", "CHF1D", "CHF3M", "CHF6M", "JPY1D", "JPY6M",
    } | (wanted_ids & cross_ids)
    if raw_curve_ids:
        has_discount_ratio = any(
            node.find("./Segments/DiscountRatio") is not None
            for node in curve_config.values()
        )
        raw_config = actual_curve_config_path if has_discount_ratio else builder_curve_config_path
        closure = build_curvebuilding_raw_curves(
            CurveBuildingRawSources(
                raw_config, builder_curve_config_path, conventions_path, market_data_path,
                asof, fixings_path,
            )
        )
        if closure.asof != asof:
            raise UnsupportedCurvesReport("raw CurveBuilding builder asof differs from original request")
        raw_curves = closure.curves
        for reference, curve_id in wanted.items():
            if curve_id in raw_curve_ids and curve_id in raw_curves:
                candidates[reference] = raw_curves[curve_id]
    if wanted_ids & {"EUR1D", "EUR3M"} and "USD-IN-EUR" not in wanted_ids:
        eur = build_exposure_eur_closure(
            ExposureEurSources(builder_curve_config_path, conventions_path, market_data_path, asof)
        )
        if eur.asof != asof:
            raise UnsupportedCurvesReport("verified EUR builder asof differs from original request")
        candidates.update({"Yield/EUR/EUR1D": eur.eur1d, "Yield/EUR/EUR3M": eur.eur3m})
    if wanted_ids & {"USD1D", "USD3M"} and not wanted_ids & {"USD6M", "USD-IN-EUR"}:
        fixed_float_selected = any(
            curve_config.get(curve_id) is not None and any(
                (segment.findtext("./Type") or "").strip() == "Cross Currency Fix Float Swap"
                for segment in curve_config[curve_id].findall("./Segments/CrossCurrency"))
            for curve_id in source_curve_ids.values()
        )
        if fixed_float_selected:
            from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve

            source_kwargs = dict(
                asof=asof, curve_config_file=actual_curve_config_path,
                conventions_file=conventions_path, market_file=market_data_path,
            )
            usd1d = build_ore_helper_curve(curve_id="USD1D", **source_kwargs)
            usd3m = build_ore_helper_curve(
                curve_id="USD3M", dependency_curves={"USD1D": usd1d.curve}, **source_kwargs)
            candidates.update({"Yield/USD/USD1D": usd1d.curve,
                               "Yield/USD/USD3M": usd3m.curve})
        else:
            usd = build_exposure_usd_closure(sources)
            if usd.asof != asof:
                raise UnsupportedCurvesReport("verified USD builder asof differs from original request")
            candidates.update({"Yield/USD/USD1D": usd.usd1d, "Yield/USD/USD3M": usd.usd3m})
    if "USD6M" in wanted_ids:
        usd6m = build_exposure_usd6m_closure(sources)
        if usd6m.asof != asof:
            raise UnsupportedCurvesReport("verified USD6M builder asof differs from original request")
        candidates.update({
            "Yield/USD/USD1D": usd6m.usd1d,
            "Yield/USD/USD3M": usd6m.usd3m,
            "Yield/USD/USD6M": usd6m.usd6m,
        })
    if "USD-IN-EUR" in wanted_ids:
        cross = build_exposure_usd_in_eur_closure(
            ExposureUsdInEurSources(
                builder_curve_config_path, conventions_path, market_data_path, asof
            )
        )
        if cross.asof != asof:
            raise UnsupportedCurvesReport("verified cross-currency builder asof differs from request")
        candidates.update({
            "Yield/EUR/EUR1D": cross.eur1d,
            "Yield/EUR/EUR3M": cross.eur3m,
            "Yield/USD/USD3M": cross.usd3m,
            "Yield/USD/USD-IN-EUR": cross.usd_in_eur,
        })
    if euribor_curve_id is not None and euribor_curve_id in wanted_ids:
        closure = build_eur_swap_curve_closure(
            EurSwapMarketSources(builder_curve_config_path, conventions_path,
                                 market_data_path, market_config_path),
            asof, pricing_role, required_indices=("EUR-EURIBOR-6M",))
        if closure.asof != asof or closure.euribor_6m.curve_id != euribor_curve_id:
            raise UnsupportedCurvesReport("selected EUR projection builder identity differs from request")
        candidates[euribor_reference] = _curve_from_snapshot(closure.euribor_6m)

    # ORE's DiscountRatio is a configured composition. Resolve its source IDs
    # from XML and apply D_base(t) * N(t) / D_denominator(t), so the recipe is
    # independent of the target curve's name.
    for reference, dependency_refs in ratio_dependencies.items():
        dependencies = tuple(candidates.get(item) for item in dependency_refs)
        if any(curve is None for curve in dependencies):
            missing = next(item for item, curve in zip(dependency_refs, dependencies) if curve is None)
            blockers[reference] = f"DiscountRatio dependency {missing} was not built"
            continue
        try:
            candidates[reference] = build_discount_ratio_curve(
                dependencies[0],
                dependencies[1],
                dependencies[2],
            )
        except (TypeError, ValueError, RuntimeError) as exc:
            blockers[reference] = f"configured DiscountRatio could not be composed: {exc}"

    extra_source_hashes: tuple[tuple[str, str], ...] = ()
    if secondary_ids:
        by_curve_id: dict[str, ql.YieldTermStructure] = {}
        dependency_reference_by_id: dict[str, str] = {}
        ambiguous_dependencies: set[str] = set()
        for _, _, candidate_reference in selected:
            parsed = _reference(candidate_reference)
            candidate = candidates.get(candidate_reference)
            if parsed is None or candidate is None:
                continue
            curve_id = parsed[1]
            previous_reference = dependency_reference_by_id.get(curve_id)
            if previous_reference is not None and previous_reference != candidate_reference:
                ambiguous_dependencies.add(curve_id)
            else:
                by_curve_id[curve_id] = candidate
                dependency_reference_by_id[curve_id] = candidate_reference

        requested_secondary: list[str] = []
        required_dependencies: set[str] = set()
        for reference, curve_id in secondary_ids.items():
            dependencies = _secondary_dependency_ids(curve_config[curve_id])
            if dependencies is None:
                blockers[reference] = "configured secondary curve has an unsupported dependency shape"
                continue
            missing = tuple(
                item for item in dependencies
                if item in ambiguous_dependencies or item not in by_curve_id
            )
            if missing:
                blockers[reference] = f"secondary curve dependencies were not selected and built: {', '.join(missing)}"
                continue
            if _is_bma_curve(curve_config[curve_id]) and fixings_path is None:
                blockers[reference] = "BMA ratio curve requires the raw fixingDataFile"
                continue
            requested_secondary.append(curve_id)
            required_dependencies.update(dependencies)

        if requested_secondary:
            try:
                uses_bma = any(
                    _is_bma_curve(curve_config[item]) for item in requested_secondary
                )
                secondary = build_curvebuilding_secondary_curves(
                    CurveBuildingSecondarySources(
                        actual_curve_config_path,
                        conventions_path,
                        market_data_path,
                        fixings_path if uses_bma else None,
                        asof,
                    ),
                    tuple(requested_secondary),
                    {item: by_curve_id[item] for item in sorted(required_dependencies)},
                )
                for reference, curve_id in secondary_ids.items():
                    if curve_id in secondary.curves:
                        candidates[reference] = secondary.curves[curve_id]
                for reference, curve_id in secondary_ids.items():
                    matching = tuple(row for row in secondary.bma_pillars if row.curve_id == curve_id)
                    if matching:
                        quote_residuals[reference] = (
                            len(matching), max(abs(row.residual) for row in matching)
                        )
                extra_source_hashes = tuple(
                    (name, digest)
                    for name, digest in secondary.source_sha256
                    if name == "fixingsFile"
                )
            except (CurveBuildingRawError, ValueError, RuntimeError) as exc:
                reason = f"configured secondary curve builder failed: {exc}"
                for reference, curve_id in secondary_ids.items():
                    if curve_id in requested_secondary:
                        blockers[reference] = reason

    new_candidates, new_blockers, new_residuals = build_missing_candidates(
        direct_zero_ids=direct_zero_ids,
        source_curve_ids=source_curve_ids,
        curve_config=curve_config,
        selected=selected,
        pricing_role=pricing_role,
        actual_curve_config_path=actual_curve_config_path,
        conventions_path=conventions_path,
        market_data_path=market_data_path,
        fixings_path=fixings_path,
        asof=asof,
        existing=candidates,
    )
    candidates.update(new_candidates)
    blockers.update(new_blockers)
    quote_residuals.update(new_residuals)

    for reference in wanted:
        if reference not in candidates:
            blockers.setdefault(reference, "verified curve builder did not produce the selected source")
    residual_rows = tuple(
        (reference, count, maximum)
        for reference, (count, maximum) in sorted(quote_residuals.items())
    )
    return candidates, blockers, extra_source_hashes, residual_rows

def _sample_curve(
    curve: ql.YieldTermStructure, asof: date, grid: tuple[tuple[str, date], ...]
) -> tuple[float, ...]:
    expected = ql.Date(asof.day, asof.month, asof.year)
    if curve.referenceDate() != expected:
        raise UnsupportedCurvesReport("verified builder curve reference date differs from raw asof")
    values = tuple(
        float(curve.discount(ql.Date(day.day, day.month, day.year), True))
        for _, day in grid
    )
    if any(not isfinite(value) or value <= 0 for value in values):
        raise UnsupportedCurvesReport("verified source curve produced invalid discount factors")
    return values
