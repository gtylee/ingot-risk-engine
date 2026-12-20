"""Resolve and construct the selected source yield-curve dependency closure."""
from __future__ import annotations

from collections.abc import Mapping as LookupMapping
from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.ore_helper_curve import build_ore_helper_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.adapters.market_inputs.exposure_ccs_yield_types import SelectedHelperCurrencyUse
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_fx_curve_helpers import (
    build_selected_fx_forward_curve, is_selected_fx_forward_curve,
)
from ingot.adapters.market_inputs.ore_helper_fixings import fixing_policy_request
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.errors import UnsupportedInputError
from ingot.conventions.ibor_fallback import (
    IborFallbackRecipe, ORE_DEFAULT_IBOR_FALLBACKS, ibor_fallback_discount,
)
from ingot.market_builders.curve_nodes import DiscountCurveNodes
from ingot.market_builders.helper_ql_state import source_curve_ql_state
from ingot.market_types import ResolvedMarketRole


def _yield_curve_id(reference: str) -> str:
    fields = reference.split("/")
    if len(fields) != 3 or fields[0] != "Yield" or not fields[-1]:
        raise ExposureCcsMarketError(f"invalid selected yield curve reference {reference!r}")
    return fields[-1]


def _selected_curves(roles: Mapping[str, ResolvedMarketRole]) -> tuple[str, ...]:
    values = set()
    for role in roles.values():
        values.update(role.objects["DiscountingCurves"].values.values())
        values.update(role.objects["IndexForwardingCurves"].values.values())
    return tuple(sorted(values))


def _validate_selected_curve_roles(
    config_root: ET.Element, roles: Mapping[str, ResolvedMarketRole],
    references: tuple[str, ...],
) -> None:
    """Bind each selected Yield path to both its curve config and role key."""
    nodes = config_root.findall("./YieldCurves/YieldCurve")
    currencies_by_reference: dict[str, list[tuple[str, str]]] = {}
    for role_name, role in roles.items():
        if role.role != role_name:
            raise ExposureCcsMarketError("selected market role key and role name differ")
        discounts = role.objects.get("DiscountingCurves")
        forwards = role.objects.get("IndexForwardingCurves")
        if discounts is None or forwards is None:
            raise ExposureCcsMarketError(f"selected market role {role_name!r} lacks yield mappings")
        for currency, reference in discounts.values.items():
            currencies_by_reference.setdefault(reference, []).append(
                (role_name, currency.strip().upper()))
        for index_name, reference in forwards.values.items():
            currency = index_name.strip().partition("-")[0].upper()
            if len(currency) != 3 or not currency.isalpha():
                raise ExposureCcsMarketError(
                    f"selected forwarding index {index_name!r} has no source currency qualifier")
            currencies_by_reference.setdefault(reference, []).append(
                (role_name, currency))

    for reference in references:
        parts = reference.split("/")
        if (len(parts) != 3 or parts[0] != "Yield" or len(parts[1]) != 3
                or not parts[1].isalpha()):
            raise ExposureCcsMarketError(f"invalid selected Yield reference {reference!r}")
        reference_currency, curve_id = parts[1].upper(), parts[2]
        selected = [node for node in nodes
                    if (node.findtext("./CurveId") or "").strip() == curve_id]
        if len(selected) != 1:
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} has missing or duplicate curve configuration")
        configured_currency = (selected[0].findtext("./Currency") or "").strip().upper()
        if not configured_currency:
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} has no configured curve currency")
        if configured_currency != reference_currency:
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} currency differs from configured curve "
                f"currency {configured_currency!r}")
        bindings = currencies_by_reference.get(reference, ())
        if not bindings or any(currency != configured_currency for _, currency in bindings):
            roles_text = sorted({role_name for role_name, _ in bindings})
            raise ExposureCcsMarketError(
                f"selected Yield reference {reference!r} currency differs from its role binding "
                f"in {roles_text}")


class _CurveReads(LookupMapping):
    """Record actual available-curve lookups during a successful recipe."""
    def __init__(self, curves):
        self.curves = curves
        self.references: set[str] = set()

    def __getitem__(self, reference):
        result = self.curves[reference]
        self.references.add(reference)
        return result

    def __contains__(self, reference):
        return reference in self.curves

    def __iter__(self):
        return iter(self.curves)

    def __len__(self):
        return len(self.curves)


def _build_curve_closure_impl(
    references: tuple[str, ...], sources: Mapping[str, Path], asof: date,
    existing: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    native_discount_references: Mapping[str, str] | None = None,
    fixing_selection=None,
    currency_use_sink: list[SelectedHelperCurrencyUse] | None = None,
    dependency_sink: dict[str, tuple[str, ...]] | None = None,
) -> tuple[dict[str, ql.YieldTermStructure], dict[str, str],
           dict[str, str], dict[str, float]]:
    curves = {reference: curve for reference, curve in existing.items()
              if reference in references}
    pending = set(references) - curves.keys()
    blockers: dict[str, str] = {}
    quote_hashes: dict[str, str] = {}
    residuals: dict[str, float] = {}
    request = fixing_policy_request(
        fixing_selection, curve_config_file=sources["curveConfigFile"],
        conventions_file=sources["conventionsFile"],
        fixing_data_file=sources.get("fixingDataFile"))
    while pending:
        progressed = False
        for reference in tuple(sorted(pending)):
            curve_id = _yield_curve_id(reference)
            try:
                config_root = ET.parse(sources["curveConfigFile"]).getroot()
                curve_nodes = [node for node in config_root.findall("./YieldCurves/YieldCurve")
                               if (node.findtext("./CurveId") or "").strip() == curve_id]
                fallback_nodes = (curve_nodes[0].findall("./Segments/IborFallback")
                                  if len(curve_nodes) == 1 else [])
                if fallback_nodes:
                    if len(fallback_nodes) != 1 or len(curve_nodes[0].findall("./Segments/*")) != 1:
                        raise UnsupportedInputError("selected curve has a mixed IborFallback recipe")
                    fallback = fallback_nodes[0]
                    original = (fallback.findtext("./IborIndex") or "").strip().upper()
                    replacement = (fallback.findtext("./RfrIndex") or "").strip().upper()
                    replacement_ref = (fallback.findtext("./RfrCurve") or "").strip()
                    defaults = ORE_DEFAULT_IBOR_FALLBACKS.get(original)
                    if (defaults is None or replacement != defaults.replacement_index
                            or not replacement_ref.startswith("Yield/")
                            or reference.rsplit("/", 1)[-1] == replacement_ref.rsplit("/", 1)[-1]):
                        raise UnsupportedInputError("selected IborFallback roles are unsupported")
                    switch = defaults.switch_date
                    if switch > asof:
                        raise UnsupportedInputError(
                            "selected IborFallback before its switch date requires the original curve")
                    replacement_curve = curves.get(replacement_ref)
                    if replacement_curve is None:
                        blockers[reference] = (
                            f"selected fallback curve {replacement_ref!r} is not uniquely built")
                        continue
                    recipe = IborFallbackRecipe(original, replacement, defaults.spread, switch)
                    dates = tuple(replacement_curve.dates())
                    discounts = tuple(ibor_fallback_discount(
                        recipe, asof, date(day.year(), day.month(), day.dayOfMonth()),
                        replacement_curve, replacement_curve) for day in dates)
                    curve = DiscountCurveNodes.from_quantlib(dates, discounts).to_quantlib(
                        replacement_curve.dayCounter(), extrapolate=True)
                    curves[reference] = curve
                    if dependency_sink is not None:
                        dependency_sink[reference] = (replacement_ref,)
                    quote_hashes[reference] = quote_hashes.get(replacement_ref, sha256(
                        f"fallback:{replacement_ref}".encode()).hexdigest())
                    residuals[reference] = residuals.get(replacement_ref, 0.0)
                    pending.remove(reference)
                    blockers.pop(reference, None)
                    progressed = True
                    continue
                spec = resolve_curve_specs(request, {curve_id})[curve_id]
                dependency = spec.discount_curve_id
                dependencies = {}
                if dependency and dependency != curve_id:
                    dependency_refs = [key for key in references
                                       if key.rsplit("/", 1)[-1] == dependency]
                    ready = [key for key in dependency_refs if key in curves]
                    if len(ready) != 1:
                        blockers[reference] = (
                            f"selected dependency {dependency!r} is not uniquely built"
                        )
                        continue
                    dependencies[dependency] = curves[ready[0]]
                built = build_ore_helper_curve(
                    asof=asof,
                    curve_id=curve_id,
                    curve_config_file=sources["curveConfigFile"],
                    conventions_file=sources["conventionsFile"],
                    market_file=sources["marketDataFile"],
                    dependency_curves=dependencies, fixings_file=sources.get("fixingDataFile"),
                    fixing_selection=fixing_selection,
                )
                if currency_use_sink is not None:
                    currency_use_sink.extend(built.currency_uses)
                curves[reference] = built.curve
                if dependency_sink is not None:
                    dependency_sink[reference] = (ready[0],) if dependencies else ()
                quote_hashes[reference] = sha256(
                    "\n".join(pillar.quote_key for pillar in built.pillars).encode()).hexdigest()
                residuals[reference] = max(abs(pillar.residual) for pillar in built.pillars)
                pending.remove(reference)
                blockers.pop(reference, None)
                progressed = True
            except (ValueError, UnsupportedInputError, KeyError, TypeError,
                    ArithmeticError, RuntimeError) as exc:
                reason = str(exc) or type(exc).__name__
                reads = _CurveReads(curves) if dependency_sink is not None else curves
                try:
                    config_root = ET.parse(sources["curveConfigFile"]).getroot()
                    if is_selected_fx_forward_curve(config_root, reference):
                        recipe = build_selected_fx_forward_curve(
                            reference=reference, asof=asof,
                            curve_config_file=sources["curveConfigFile"],
                            conventions_file=sources["conventionsFile"],
                            market_file=sources["marketDataFile"],
                            fixings_file=sources.get("fixingDataFile"),
                            fixing_selection=fixing_selection,
                            available_curves=reads, selected_spots=selected_spots,
                            native_discount_references=native_discount_references or {},
                        )
                    else:
                        recipe = build_ccs_source_yield_curve(
                            reference=reference, asof=asof,
                            curve_config_file=sources["curveConfigFile"],
                            conventions_file=sources["conventionsFile"],
                            market_file=sources["marketDataFile"],
                            fixings_file=sources.get("fixingDataFile"),
                            fixing_selection=fixing_selection,
                            available_curves=reads, selected_spots=selected_spots,
                        )
                except (ValueError, UnsupportedInputError, KeyError,
                        TypeError, ArithmeticError, RuntimeError) as recipe_exc:
                    blockers[reference] = f"{reason}; source recipe: {recipe_exc}"
                else:
                    if currency_use_sink is not None:
                        currency_use_sink.extend(recipe.selected_currency_uses)
                        if not recipe.selected_currency_uses:
                            from ingot.adapters.market_inputs.ore_helper_curve import (
                                _selected_helper_currency_uses,
                            )
                            try:
                                selected_spec = resolve_curve_specs(request, {curve_id})[curve_id]
                                currency_use_sink.extend(_selected_helper_currency_uses(
                                    selected_spec, recipe.pillars,
                                    sources["curveConfigFile"], sources["conventionsFile"]))
                            except (ValueError, UnsupportedInputError, KeyError, TypeError):
                                # Specialized recipes publish their own currency
                                # fields when available; an unsupported generic
                                # spec must remain uncovered, never invented.
                                pass
                    curves[reference] = recipe.curve
                    if dependency_sink is not None:
                        dependency_sink[reference] = tuple(sorted(reads.references))
                    quote_hashes[reference] = sha256(
                        "\n".join(pillar.quote_key for pillar in recipe.pillars).encode()
                    ).hexdigest()
                    residuals[reference] = max(
                        abs(pillar.residual) for pillar in recipe.pillars)
                    pending.remove(reference)
                    blockers.pop(reference, None)
                    progressed = True
        if not progressed:
            break
    for reference in pending:
        blockers.setdefault(reference, "selected curve recipe is not supported by the helper builder")
    return curves, blockers, quote_hashes, residuals


def _build_curve_closure(
    references: tuple[str, ...], sources: Mapping[str, Path], asof: date,
    existing: Mapping[str, ql.YieldTermStructure],
    selected_spots: Mapping[str, CcsFxSpot],
    native_discount_references: Mapping[str, str] | None = None,
    fixing_selection=None,
    currency_use_sink: list[SelectedHelperCurrencyUse] | None = None,
    dependency_sink: dict[str, tuple[str, ...]] | None = None,
) -> tuple[dict[str, ql.YieldTermStructure], dict[str, str],
           dict[str, str], dict[str, float]]:
    with source_curve_ql_state(asof, at_par_coupons=True):
        return _build_curve_closure_impl(
            references, sources, asof, existing, selected_spots,
            native_discount_references, fixing_selection, currency_use_sink, dependency_sink)
