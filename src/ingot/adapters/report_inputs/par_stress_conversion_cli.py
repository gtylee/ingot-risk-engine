"""Bounded public report route for one source-owned par stress conversion."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import resolve_pricing_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.risk_inputs.ore_par_instruments import resolve_par_instruments
from ingot.adapters.risk_inputs.ore_par_stress_conversion_private import (
    bind_private_par_stress_conversion_request, stage_private_par_stress_conversion,
)
from ingot.adapters.risk_inputs.ore_par_stress_conversion_serializer_private import (
    serialize_private_par_stress_conversion,
)
from ingot.adapters.risk_inputs.ore_zero_to_par_private import SpreadedParCurveRole
from ingot.adapters.ore_xml import _param, _resolve
from ingot.adapters.report_inputs.par_stress_conversion_source_contract import (
    simulation_curve_source as _simulation_curve_source,
    solver_accuracy as _solver_accuracy,
)
from ingot.errors import UnsupportedInputError
from ingot.market.build import build_market_from_snapshot
from ingot.market_builders.spreaded_stress_curve import SpreadedStressCurve
from ingot.ore_definitions.sensitivity import parse_sensitivity_xml
from ingot.reports.publication import report_filename
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift


_ANCILLARY_NATIVE_OUTPUTS = (
    "marketdata.csv", "fixings.csv", "dividends.csv", "pricingstats.csv", "runtimes.csv",
)


def _active_analytic_names(root: ET.Element) -> tuple[str, ...]:
    analytics = root.findall("./Analytics")
    if len(analytics) != 1:
        raise UnsupportedInputError("parStressConversion needs one Analytics block")
    return tuple((node.get("type") or "").strip() for node in analytics[0].findall("./Analytic")
                 if (node.findtext("./Parameter[@name='active']") or "N").strip().upper() == "Y")


def _calibration_native_outputs(root: ET.Element) -> tuple[str, ...]:
    curves = root.findall("./Analytics/Analytic[@type='curves']")
    if len(curves) > 1:
        raise UnsupportedInputError("ambiguous curves analytics for calibration output")
    enabled = True
    if curves:
        controls = curves[0].findall("./Parameter[@name='outputTodaysMarketCalibration']")
        if len(controls) > 1:
            raise UnsupportedInputError("duplicate outputTodaysMarketCalibration parameters")
        if controls:
            if set(controls[0].attrib) != {"name"} or len(controls[0]):
                raise UnsupportedInputError("outputTodaysMarketCalibration is malformed")
            token = (controls[0].text or "").strip().casefold()
            if token not in {"y", "n", "true", "false"}:
                raise UnsupportedInputError("outputTodaysMarketCalibration must be a native boolean")
            enabled = token in {"y", "true"}
    if not enabled:
        return ()
    return "todaysmarketcalibration.csv", "todaysmarketcalibration_cashflows.csv"


def _project_market_request(root: ET.Element, currency: str) -> ET.Element:
    projected = ET.fromstring(ET.tostring(root, encoding="unicode"))
    analytics = projected.find("./Analytics")
    if analytics is None:
        raise UnsupportedInputError("parStressConversion has no Analytics block")
    for analytic in list(analytics):
        analytics.remove(analytic)
    npv = ET.SubElement(analytics, "Analytic", {"type": "npv"})
    for name, value in (("active", "Y"), ("baseCurrency", currency),
                        ("outputFileName", "npv.csv")):
        ET.SubElement(npv, "Parameter", {"name": name}).text = value
    return projected


def _factor_keys(definitions) -> tuple[RiskFactorKey, ...]:
    result = []
    for definition in definitions.shifts:
        if definition.family == "DiscountCurves":
            kind, coordinate = "DISCOUNT_CURVE", "pillar"
        elif definition.family == "IndexCurves":
            kind, coordinate = "INDEX_CURVE", "tenor"
        else:
            raise UnsupportedInputError("parStressConversion contains a non-rate source axis")
        result.extend(RiskFactorKey(kind, definition.qualifier, {coordinate: tenor})
                      for tenor in definition.tenors)
    return tuple(result)


def _resolved_shifts(definitions, snapshot) -> tuple[ResolvedShift, ...]:
    result = []
    for definition in definitions.shifts:
        if definition.family == "DiscountCurves":
            kind, ore_type, coordinate, source_role = (
                "DISCOUNT_CURVE", "DiscountCurve", "pillar", "DiscountingCurves")
        elif definition.family == "IndexCurves":
            kind, ore_type, coordinate, source_role = (
                "INDEX_CURVE", "IndexCurve", "tenor", "IndexForwardingCurves")
        else:
            raise UnsupportedInputError("parStressConversion contains a non-rate source axis")
        currency = definition.currency
        if not currency and definition.family == "DiscountCurves":
            currency = definition.qualifier.upper()
        if not currency and definition.family == "IndexCurves":
            curve_id = snapshot.index_forward_curves.get(definition.qualifier)
            curve = snapshot.curve_specs.get(curve_id) if curve_id else None
            currency = curve.currency if curve is not None else None
        if not currency:
            raise UnsupportedInputError("parStressConversion selected factor has no source currency")
        for index, tenor in enumerate(definition.tenors):
            key = RiskFactorKey(kind, definition.qualifier, {coordinate: tenor})
            result.append(ResolvedShift(
                key, OREFactorLabel(ore_type, definition.qualifier, index),
                BuiltNodeKey(f"source:{definition.family}:{definition.qualifier}:{tenor}"), source_role,
                "zero_rate", "decimal", currency, "interest_rate",
                definition.shift_size, definition.shift_type.casefold(),
                definition.shift_scheme.casefold(),
            ))
    return tuple(result)


def _require_empty_portfolio(path: Path) -> None:
    try:
        portfolio = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedInputError(f"cannot read parStressConversion portfolio: {exc}") from exc
    if portfolio.tag != "Portfolio" or list(portfolio):
        raise UnsupportedInputError("public parStressConversion supports only an explicitly empty Portfolio")


def _require_output_basename(name: str) -> None:
    if not report_filename(name):
        raise UnsupportedInputError("stressZeroScenarioDataFile must be a plain output filename")


def _validate_result_name(name: str, reserved: tuple[str, ...]) -> None:
    if name.casefold() == "ingot_original_report_manifest.json":
        raise UnsupportedInputError("parStressConversion output collides with the report manifest")
    if name.casefold() in {item.casefold() for item in reserved}:
        raise UnsupportedInputError("parStressConversion result filename collides with a reserved output")


def build_par_stress_conversion_cli_bundle(source: Path, *, root: ET.Element):
    """Build one empty-portfolio, absolute EUR par-stress conversion report."""
    from ingot.adapters.original_cli_reports import OriginalCliReportBundle

    source = Path(source).resolve()
    if root.tag != "ORE" or _active_analytic_names(root) != ("parStressConversion",):
        raise UnsupportedInputError(
            "parStressConversion public scope requires it as the only active analytic")
    setup = root.find("./Setup")
    analytic = root.find("./Analytics/Analytic[@type='parStressConversion']")
    if setup is None or analytic is None:
        raise UnsupportedInputError("parStressConversion source is incomplete")
    for name in ("marketDataLoaderInput", "marketDataLoaderOutput"):
        nodes = setup.findall(f"./Parameter[@name='{name}']")
        if len(nodes) > 1 or any((node.text or "").strip() for node in nodes):
            raise UnsupportedInputError(f"parStressConversion does not support Setup {name}")
    output_nodes = analytic.findall("./Parameter[@name='stressZeroScenarioDataFile']")
    if len(output_nodes) != 1:
        raise UnsupportedInputError("parStressConversion needs one result output filename")
    output_name = (output_nodes[0].text or "").strip()
    _require_output_basename(output_name)

    case_root = source.parent.parent if source.parent.name.casefold() == "input" else source.parent
    input_dir = _resolve(case_root, _param(setup, "inputPath", "Input"))
    sensitivity_name = _param(analytic, "sensitivityConfigFile")
    sensitivity_path = _resolve(input_dir, sensitivity_name)
    sensitivity = parse_sensitivity_xml(sensitivity_path)
    discount_defs = tuple(item for item in sensitivity.shifts if item.family == "DiscountCurves")
    if len(discount_defs) != 1:
        raise UnsupportedInputError("parStressConversion needs one discount curve qualifier")
    currency = discount_defs[0].qualifier.upper()
    if currency != "EUR":
        raise UnsupportedInputError("public parStressConversion is restricted to the verified EUR scope")
    index_defs = tuple(item for item in sensitivity.shifts if item.family == "IndexCurves")
    if len(index_defs) != 1:
        raise UnsupportedInputError("parStressConversion needs one named index curve qualifier")
    accuracy = _solver_accuracy(analytic)
    simulation_path, simulation_interpolation, simulation_extrapolation = _simulation_curve_source(
        input_dir, _param(analytic, "marketConfigFile"), currency=currency,
        index=index_defs[0].qualifier,
        supported_tenors=tuple(tenor.upper() for tenor in discount_defs[0].tenors),
    )
    calibration_outputs = _calibration_native_outputs(root)
    deferred = (*_ANCILLARY_NATIVE_OUTPUTS, *calibration_outputs)
    _validate_result_name(output_name, deferred)

    market_request, roles = resolve_pricing_request(
        source, root=_project_market_request(root, currency),
        analytic_scope=frozenset({"npv"}), allow_empty_portfolio=True,
    )
    factor_keys = _factor_keys(sensitivity)
    snapshot = load_market_snapshot(market_request, risk_factor_keys=factor_keys,
                                    pricing_role=roles["pricing"])
    request = bind_private_par_stress_conversion_request(source, snapshot)
    if request.source_paths.get("analytic:marketConfigFile") != simulation_path:
        raise UnsupportedInputError("bound simulation market differs from the validated source file")
    _require_empty_portfolio(request.source_paths["setup:portfolioFile"])
    base = build_market_from_snapshot(market_request, snapshot)
    shifts = _resolved_shifts(sensitivity, snapshot)
    instruments = resolve_par_instruments(
        request.source_paths["analytic:sensitivityConfigFile"],
        request.source_paths["setup:conventionsFile"], shifts, snapshot.index_overrides,
        base_currency=currency,
    )
    if any(not hasattr(item, "key") for item in instruments):
        raise UnsupportedInputError("parStressConversion contains an unsupported par helper")
    discount_curve = base.discount_curves.get(currency)
    if discount_curve is None:
        raise UnsupportedInputError("selected EUR discount curve is unavailable")
    asof = ql.Date(base.asof.day, base.asof.month, base.asof.year)
    from ingot.adapters.risk_inputs.ore_par_instruments import par_quotes_and_pillars

    _, pillars = par_quotes_and_pillars(instruments, base, at_par=market_request.use_at_par_coupons_trades)
    grid_dates = tuple(sorted(set(pillars.values())))
    if not grid_dates or grid_dates[0] <= asof:
        raise UnsupportedInputError("parStressConversion helper grid is empty or nonpositive")
    day_counter = discount_curve.dayCounter()
    grid_times = tuple(float(day_counter.yearFraction(asof, day)) for day in grid_dates)
    grid_discounts = tuple(float(discount_curve.discount(day)) for day in grid_dates)
    shift_times = tuple(float(day_counter.yearFraction(asof, day))
                        for day in (pillars[key] for key in request.helper_keys))
    query_dates = tuple(asof + days for days in range((grid_dates[-1] - asof) + 1))
    query_times = tuple(float(day_counter.yearFraction(asof, day)) for day in query_dates)
    query_discounts = tuple(float(discount_curve.discount(day)) for day in query_dates)
    provenance = base.provenance.get(f"discount:{currency}", {})
    source_hashes = provenance.get("source_sha256", {})
    curve_hash = next(iter(source_hashes.values()), None)
    if not isinstance(curve_hash, str):
        raise UnsupportedInputError("selected EUR curve has no source digest")
    state = SpreadedStressCurve(
        request.discount_curve_reference, curve_hash, grid_times, grid_discounts,
        shift_times, tuple(0.0 for _ in shift_times), "Absolute", query_times,
        query_discounts, simulation_interpolation, simulation_extrapolation,
    )
    curve_roles = (
        SpreadedParCurveRole("discount", request.discount_qualifier, state, query_dates),
        SpreadedParCurveRole("forward", request.index_qualifier, state, query_dates),
    )
    stage, _ = stage_private_par_stress_conversion(
        request, instruments, base, curve_roles,
        at_par=market_request.use_at_par_coupons_trades,
        accuracy=accuracy,
    )
    serialized = serialize_private_par_stress_conversion(request, stage,
                                                          asof=base.asof)
    if serialized.content is None:
        raise UnsupportedInputError("parStressConversion serializer returned no content")

    artifacts = [dict(
        name=f"analytic_output:parStressConversion/{output_name}",
        analytic="parStressConversion", requested=True, status="COMPLETE",
        output_files=(output_name,), row_count=len(serialized.discount_keys) + len(serialized.index_keys),
        scope={"discount_rows": len(serialized.discount_keys),
               "index_rows": len(serialized.index_keys)},
    )]
    artifacts.append(dict(
        name="parStressConversion_native_ancillary", analytic="parStressConversion",
        requested=True, status="DEFERRED", output_files=(), row_count=None,
        blockers=("native market/fixing/dividend, pricing-statistics and runtime companion reports are not produced",),
        unavailable_native_outputs=_ANCILLARY_NATIVE_OUTPUTS,
    ))
    if calibration_outputs:
        artifacts.append(dict(
            name="parStressConversion_native_calibration", analytic="parStressConversion",
            requested=True, status="DEFERRED", output_files=(), row_count=None,
            blockers=("native today's-market calibration companions are not produced",),
            unavailable_native_outputs=calibration_outputs,
        ))
    return OriginalCliReportBundle(
        "par_stress_conversion", source, sha256(source.read_bytes()).hexdigest(),
        ("parStressConversion",), {output_name: serialized.content}, False,
        "explicit empty Portfolio; one absolute EUR discount/index par conversion",
        tuple(artifacts),
    )


__all__ = ["build_par_stress_conversion_cli_bundle"]
