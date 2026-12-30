"""Build source-selected equity payment and forecast curve dependency closure."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Protocol
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.market_inputs.exposure_ccs_surface_market import CcsFxSpot
from ingot.adapters.market_inputs.exposure_ccs_yield_recipes import build_ccs_source_yield_curve
from ingot.adapters.ore_curve_inputs import resolve_curve_specs
from ingot.adapters.ore_fx_conventions import resolve_fx_spot_convention
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.domain import RunRequest
from ingot.adapters.risk_inputs.ore_cross_currency_declarations import _configured_convention, _source_segments
from ingot.adapters.risk_inputs.ore_cross_currency_curve import build_cross_currency_curve
from ingot.market.ql_conventions import _source_calendar
from ingot.market_builders.helper_curve_cashflows import build_helper_curve_with_cashflows
from ingot.market_types import BuiltMarket
from ingot.sensitivity.coupon_mode import coupon_mode
from ingot.adapters.risk_inputs.ore_market import _coupon_policy
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class EquityRiskCurves:
    market: BuiltMarket
    source_curves: Mapping[str, ql.YieldTermStructure]
    raw_quotes: Mapping[str, float]


class EquityCurveSource(Protocol):
    """Source curve construction shared by ordinary and sensitivity equity pricing."""

    @property
    def entrypoint(self) -> Path: ...
    @property
    def request(self) -> RunRequest: ...


def _quotes(source: EquityCurveSource) -> tuple[dict[str, float], set[str]]:
    output = {}
    duplicate = set()
    asof = source.request.context.asof.strftime("%Y%m%d")
    for line in source.request.market_data_file.read_text().splitlines():
        fields = line.partition("#")[0].split()
        if not fields or fields[0] != asof:
            continue
        if len(fields) != 3 or not isfinite(float(fields[2])):
            raise UnsupportedSensitivityError("invalid raw equity market quote")
        if fields[1] in output:
            duplicate.add(fields[1])
        output[fields[1]] = float(fields[2])
    return output, duplicate


def build_equity_risk_curves(source: EquityCurveSource, currencies: set[str],
                             forecast_ids: set[str], *, additional_curve_ids: set[str] | None = None,
                             projections: Mapping[str, str] | None = None,
                             equity_quote_ids: set[str] | None = None) -> EquityRiskCurves:
    """Resolve configured curves recursively through existing source helper builders."""
    request = source.request
    mode = _coupon_policy(source.entrypoint, "useAtParCouponsCurves")
    role = resolve_pricing_configuration(request.market_config_file, request.market_configuration)
    config_root = ET.parse(request.curve_config_file).getroot()
    configs = {}
    for node in config_root.findall("./YieldCurves/YieldCurve"):
        identifier = node.findtext("CurveId")
        if identifier in configs or not identifier:
            raise UnsupportedSensitivityError("duplicate source yield curve identity")
        configs[identifier] = node
    quotes, duplicates = _quotes(source)
    if duplicates & (equity_quote_ids or set()):
        raise UnsupportedSensitivityError("duplicate selected raw equity quote")
    spots = {}
    for pair, ref in role.objects["FxSpots"].values.items():
        parts = ref.split("/")
        key = "FX/RATE/" + "/".join(parts[1:])
        if len(parts) != 3 or parts[0] != "FX" or pair != "".join(parts[1:]):
            raise UnsupportedSensitivityError("malformed source equity FX spot identity")
        if key in quotes:
            if key in duplicates:
                raise UnsupportedSensitivityError("duplicate selected FX spot quote")
            spots[ref] = CcsFxSpot(ref, pair, key, quotes[key])
    discount_ids = {}
    for currency in currencies:
        ref = role.objects["DiscountingCurves"].values.get(currency, "")
        pieces = ref.split("/")
        if len(pieces) != 3 or pieces[:2] != ["Yield", currency]:
            raise UnsupportedSensitivityError("missing configured equity discount curve")
        discount_ids[currency] = pieces[2]
    curves, specs, index_overrides, visiting = {}, {}, {}, set()
    def reference(identifier: str) -> str:
        node = configs.get(identifier)
        if node is None:
            raise UnsupportedSensitivityError(f"missing source yield dependency {identifier!r}")
        return f"Yield/{node.findtext('Currency')}/{identifier}"

    def build(identifier: str):
        if identifier in curves:
            return
        if identifier in visiting:
            raise UnsupportedSensitivityError("source yield dependency cycle")
        visiting.add(identifier)
        ref = reference(identifier)
        node = configs[identifier]
        dependencies = {item.text.strip() for item in node.iter()
                        if item.tag in {"DiscountCurve", "ProjectionCurve", "ProjectionCurvePay",
                                        "ProjectionCurveReceive", "ProjectionCurveDomestic",
                                        "ProjectionCurveForeign"}
                        and item.text and item.text.strip() and item.text.strip() != identifier}
        for depend in sorted(dependencies):
            build(depend)
        # Reuse the generic source-resolved simple helper path, and the
        # established raw source recipe for tenor-basis/cross-currency curves.
        if all(segment.tag == "Simple" for segment in node.findall("./Segments/*")):
            spec = resolve_curve_specs(request, {identifier})[identifier]
            specs[identifier] = spec
            selected = {item.quote_id: quotes[item.quote_id] for item in spec.quote_specs
                        if item.quote_id in quotes}
            if set(selected) & duplicates:
                raise UnsupportedSensitivityError("duplicate selected raw curve quote")
            dep = {key: curves[key] for key in dependencies if key == spec.discount_curve_id
                   and any(segment.segment_type == "Swap" for segment in spec.helper_segments)}
            recipe = build_helper_curve_with_cashflows(request.context.asof, spec, selected,
                                                       dependency_curves=dep)
            index_overrides.update(spec.index_overrides)
        else:
            segments = _source_segments(node)
            basis = next((item for item in segments if item.kind == "Cross Currency Basis Swap"), None)
            fields = (_configured_convention(request.conventions_file, basis.convention_id, "CrossCurrencyBasis")
                      if basis else {})
            if fields.get("IsResettable", "").casefold() in {"y", "true", "1"}:
                fx = next((item for item in segments if item.kind == "FX Forward"), None)
                if len(segments) != 2 or fx is None:
                    raise UnsupportedSensitivityError("unsupported resettable equity funding curve segments")
                chosen_quotes = {key: quotes[key] for item in segments for key in item.quote_ids}
                chosen_quotes.update({item.spot_rate_id: quotes[item.spot_rate_id] for item in segments})
                if set(chosen_quotes) & duplicates:
                    raise UnsupportedSensitivityError("duplicate selected resettable curve quote")
                result, _, _ = build_cross_currency_curve(
                    asof=request.context.asof, curve_id=identifier, curve_currency=node.findtext("Currency"),
                    fx_segment=fx, basis_segment=basis,
                    fx_fields=_configured_convention(request.conventions_file, fx.convention_id, "FX"),
                    basis_fields=fields, quote_values=chosen_quotes,
                    curve_currencies={key: configs[key].findtext("Currency") for key in {*curves, identifier}},
                    dependencies=curves,
                    index_overrides={key: spec.index_overrides for key, spec in specs.items()},
                    day_counter_name=node.findtext("YieldCurveDayCounter") or "A365",
                    extrapolate=(node.findtext("Extrapolation") or "true").casefold() in {"y", "true", "1"})
                curves[identifier] = result
                visiting.remove(identifier)
                return
            recipe = build_ccs_source_yield_curve(
                reference=ref, asof=request.context.asof, curve_config_file=request.curve_config_file,
                conventions_file=request.conventions_file, market_file=request.market_data_file,
                fixings_file=request.fixing_data_file,
                available_curves={reference(key): value for key, value in curves.items()},
                selected_spots=spots)
        curves[identifier] = recipe.curve
        visiting.remove(identifier)

    with coupon_mode(mode):
        for identifier in sorted(set(discount_ids.values()) | forecast_ids | (additional_curve_ids or set())
                                 | set((projections or {}).values())):
            build(identifier)
    discounts = {ccy: curves[identifier] for ccy, identifier in discount_ids.items()}
    asof = ql.Date.from_date(request.context.asof)
    fx = {}
    for ref, spot in spots.items():
        source_ccy, target_ccy = ref.split("/")[1:]
        if source_ccy not in discounts or target_ccy not in discounts:
            continue
        convention = resolve_fx_spot_convention(request.conventions_file, (source_ccy, target_ccy))
        calendar = _source_calendar(convention.advance_calendar)
        spot_date = calendar.advance(asof, convention.spot_days, ql.Days, ql.Following)
        fx[source_ccy, target_ccy] = (spot.value * discounts[target_ccy].discount(spot_date)
                                     / discounts[source_ccy].discount(spot_date))
    material = BuiltMarket(request.context.asof, request.context.base_currency, discounts,
                           {index: curves[id] for index, id in (projections or {}).items()},
                           fx, {}, {}, index_overrides)
    return EquityRiskCurves(material, MappingProxyType(curves), MappingProxyType(quotes))
