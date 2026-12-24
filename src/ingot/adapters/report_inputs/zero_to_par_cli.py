"""Source-bound public publisher for a narrow ORE zero-to-par request."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import resolve_pricing_request
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.risk_inputs.ore_par_instruments import resolve_par_instruments, par_quotes_and_pillars
from ingot.adapters.risk_inputs.ore_zero_to_par_private import SpreadedParCurveRole
from ingot.adapters.risk_inputs.ore_zero_to_par_private_runner import run_private_zero_to_par_report
from ingot.adapters.risk_inputs.ore_zero_to_par_request import bind_private_zero_to_par_request
from ingot.market.build import build_market_from_snapshot
from ingot.market_builders.spreaded_stress_curve import SpreadedStressCurve
from ingot.risk_factors import BuiltNodeKey, OREFactorLabel, RiskFactorKey
from ingot.sensitivity.types import ResolvedShift


def _todays_market_calibration_requested(root: ET.Element) -> bool:
    """Read ORE's global calibration-report switch from the curves analytic.

    InputParameters defaults this switch to true. OREApp only changes it from
    the ``curves`` parameter group, so absence of the analytic or parameter is
    a request for the two native companions, not an opt-out.
    """
    from ingot.adapters.ore_equity_source_xml import source_boolean, unique_node

    curves = root.findall("./Analytics/Analytic[@type='curves']")
    if len(curves) > 1:
        raise ValueError("ambiguous curves analytics for today's-market calibration flag")
    if not curves:
        return True
    control = unique_node(
        curves[0], "./Parameter[@name='outputTodaysMarketCalibration']")
    if control is None:
        return True
    if set(control.attrib) != {"name"} or len(control):
        raise ValueError("outputTodaysMarketCalibration must be one native boolean parameter")
    return source_boolean((control.text or "").strip(), "outputTodaysMarketCalibration")


def _deferred_calibration_artifact(root: ET.Element) -> dict[str, object] | None:
    """Describe native default-on companions that this scoped route lacks."""
    output_names = _requested_calibration_output_filenames(root)
    if not output_names:
        return None

    return dict(
        name="market_calibration", analytic="curves", requested=True, status="DEFERRED",
        output_files=(), row_count=None,
        blockers=("native today's-market calibration is enabled or defaults to enabled; "
                  "these companions are not produced by the zero-to-par adapter",),
        unavailable_native_outputs=output_names,
    )


def _requested_calibration_output_filenames(root: ET.Element) -> tuple[str, ...]:
    """Return the native calibration destinations only when ORE requests them."""
    if not _todays_market_calibration_requested(root):
        return ()
    from ingot.reports.market_calibration import MARKET_CALIBRATION_FILENAME
    from ingot.reports.market_calibration_full import MARKET_CALIBRATION_CASHFLOWS_FILENAME

    return MARKET_CALIBRATION_FILENAME, MARKET_CALIBRATION_CASHFLOWS_FILENAME


def _validate_zero_to_par_output_destination(filename: str, calibration_outputs: tuple[str, ...]) -> None:
    """Reject aliases of deferred native outputs before report calculation/publication."""
    from ingot.reports.publication import report_filename

    if not report_filename(filename):
        raise ValueError("zero-to-par report filename must be a plain filename")
    normalized = filename.casefold()
    if any(normalized == output.casefold() for output in calibration_outputs):
        raise ValueError("zero-to-par report filename collides with a requested native calibration output")


def _pricing_request_projection(root: ET.Element, currency: str) -> ET.Element:
    """Project the selected market through the existing request resolver in memory.

    ZeroToParShift has no ordinary pricing analytic. The projection asks the
    existing source resolver for an empty pricing portfolio solely to load its
    selected market; the original ORE document remains the bound source.
    """
    projected = ET.fromstring(ET.tostring(root, encoding="unicode"))
    analytics = projected.find("./Analytics")
    if analytics is None:
        raise ValueError("zero-to-par request has no Analytics block")
    for analytic in list(analytics):
        analytics.remove(analytic)
    npv = ET.SubElement(analytics, "Analytic", {"type": "npv"})
    for name, value in (("active", "Y"), ("baseCurrency", currency), ("outputFileName", "npv.csv")):
        ET.SubElement(npv, "Parameter", {"name": name}).text = value
    return projected


def _resolved_shifts(request, snapshot) -> tuple[ResolvedShift, ...]:
    by_family = {"DiscountCurves": ("DISCOUNT_CURVE", "DiscountCurve", "pillar", "DiscountingCurves"),
                 "IndexCurves": ("INDEX_CURVE", "IndexCurve", "tenor", "IndexForwardingCurves")}
    result: list[ResolvedShift] = []
    for definition in request.discount, request.index:
        family = "DiscountCurves" if definition.role == "discount" else "IndexCurves"
        kind, ore_type, coordinate, source_role = by_family[family]
        for index, tenor in enumerate(definition.tenors):
            key = RiskFactorKey(kind, definition.qualifier, {coordinate: tenor})
            label = OREFactorLabel(ore_type, definition.qualifier, index)
            result.append(ResolvedShift(
                key, label, BuiltNodeKey(f"node:{definition.curve_id}:{tenor}"), source_role,
                "zero_rate", "decimal", definition.currency, "interest_rate",
                definition.shift_size, definition.shift_type.casefold(), definition.shift_scheme.casefold(),
            ))
    return tuple(result)


def build_zero_to_par_cli_bundle(source: Path, *, root: ET.Element):
    """Compute and stage one fully source-bound ``parshifts`` report.

    The caller retains ownership of the common atomic publisher. This adapter
    rejects unsupported selections before creating report bytes.
    """
    source = Path(source).resolve()
    active = tuple((node.get("type") or "").strip() for node in root.findall("./Analytics/Analytic")
                   if (node.findtext("./Parameter[@name='active']") or "N").strip().upper() == "Y")
    if active != ("zeroToParShift",):
        raise ValueError("zero-to-par public scope requires zeroToParShift as the only active analytic")

    # Resolve the typed analytic first against the selected market. Its two
    # declared curve families provide the only factors requested from the
    # standard market snapshot loader.
    from ingot.adapters.ore_xml import _param, _resolve
    setup = root.find("./Setup")
    if setup is None:
        raise ValueError("zero-to-par request has no Setup block")
    case_root = source.parent.parent if source.parent.name.casefold() == "input" else source.parent
    input_dir = _resolve(case_root, _param(setup, "inputPath", "Input"))
    analytic = root.find("./Analytics/Analytic[@type='zeroToParShift']")
    if analytic is None:
        raise ValueError("zero-to-par analytic is missing")
    sensitivity_name = _param(analytic, "sensitivityConfigFile")
    sensitivity_path = _resolve(input_dir, sensitivity_name)
    from ingot.ore_definitions.sensitivity import parse_sensitivity_xml
    definitions = parse_sensitivity_xml(sensitivity_path)
    discount_defs = tuple(item for item in definitions.shifts if item.family == "DiscountCurves")
    index_defs = tuple(item for item in definitions.shifts if item.family == "IndexCurves")
    if len(discount_defs) != 1 or len(index_defs) != 1:
        raise ValueError("zero-to-par scope requires one selected discount and index curve")
    currency = discount_defs[0].qualifier.upper()

    # Reuse the standard request, market-role and market-snapshot resolvers.
    market_request, roles = resolve_pricing_request(
        source, root=_pricing_request_projection(root, currency),
        analytic_scope=frozenset({"npv"}), allow_empty_portfolio=True,
    )
    factor_keys = tuple(
        RiskFactorKey("DISCOUNT_CURVE", discount_defs[0].qualifier, {"pillar": tenor})
        for tenor in discount_defs[0].tenors
    ) + tuple(
        RiskFactorKey("INDEX_CURVE", index_defs[0].qualifier, {"tenor": tenor})
        for tenor in index_defs[0].tenors
    )
    snapshot = load_market_snapshot(market_request, risk_factor_keys=factor_keys,
                                    pricing_role=roles["pricing"])
    typed = bind_private_zero_to_par_request(source, snapshot)
    calibration_outputs = _requested_calibration_output_filenames(root)
    _validate_zero_to_par_output_destination(typed.par_shifts_filename, calibration_outputs)
    if typed.simulation_interpolation != "LogLinear" or typed.simulation_extrapolation != "FlatZero":
        raise ValueError("zero-to-par public scope requires the represented LogLinear/FlatZero simulation curve")
    base = build_market_from_snapshot(market_request, snapshot)
    instruments = resolve_par_instruments(
        sensitivity_path, typed.source_paths["conventions"], _resolved_shifts(typed, snapshot),
        snapshot.index_overrides, base_currency=currency,
    )
    if any(not hasattr(item, "key") for item in instruments):
        raise ValueError("zero-to-par public scope contains an unsupported par helper")
    curve = base.discount_curves.get(currency)
    if curve is None:
        raise ValueError("zero-to-par selected discount curve is unavailable")
    asof = ql.Date(base.asof.day, base.asof.month, base.asof.year)
    _, pillars = par_quotes_and_pillars(instruments, base, at_par=market_request.use_at_par_coupons_trades)
    grid_dates = tuple(sorted(set(pillars.values())))
    if not grid_dates or grid_dates[0] <= asof:
        raise ValueError("zero-to-par helper grid is empty or includes a nonpositive tenor")
    dc = curve.dayCounter()
    grid_times = tuple(float(dc.yearFraction(asof, value)) for value in grid_dates)
    grid_discounts = tuple(float(curve.discount(value)) for value in grid_dates)
    shift_times = tuple(float(dc.yearFraction(asof, ql.NullCalendar().advance(asof, ql.Period(tenor))))
                        for tenor in typed.discount.tenors)
    sim_end = max(ql.NullCalendar().advance(asof, ql.Period(tenor))
                  for tenor in typed.simulation_curve_tenors)
    max_date = max(sim_end, grid_dates[-1])
    query_dates_list = [asof]
    while query_dates_list[-1] < max_date:
        query_dates_list.append(query_dates_list[-1] + 1)
    query_dates = tuple(query_dates_list)
    query_times = tuple(float(dc.yearFraction(asof, value)) for value in query_dates)
    query_discounts = tuple(float(curve.discount(value)) for value in query_dates)
    provenance = base.provenance.get(f"discount:{currency.upper()}", {})
    source_hashes = provenance.get("source_sha256", {})
    curve_source_hash = next(iter(source_hashes.values()), None)
    if not isinstance(curve_source_hash, str):
        raise ValueError("zero-to-par selected curve has no source digest")
    state = SpreadedStressCurve(
        typed.discount.source_reference, curve_source_hash, grid_times, grid_discounts,
        shift_times, typed.discount.stress_shifts, typed.discount.stress_shift_type,
        query_times, query_discounts, "LogLinear", "FlatZero",
    )
    role_bindings = (
        SpreadedParCurveRole("discount", typed.discount.qualifier, state, query_dates),
        SpreadedParCurveRole("forward", typed.index.qualifier, state, query_dates),
    )
    stage = run_private_zero_to_par_report(
        typed, instruments, base, role_bindings, at_par=market_request.use_at_par_coupons_trades,
    )
    artifacts = [dict(
        name=f"analytic_output:zeroToParShift/{stage.filename}", analytic="zeroToParShift",
        requested=True, status="COMPLETE", output_files=(stage.filename,),
        row_count=len(stage.row_keys),
    )]
    calibration_artifact = _deferred_calibration_artifact(root)
    if calibration_artifact is not None:
        artifacts.append(calibration_artifact)
    from ingot.adapters.original_cli_reports import OriginalCliReportBundle

    return OriginalCliReportBundle(
        "zero_to_par_shift", source, sha256(source.read_bytes()).hexdigest(),
        ("zeroToParShift",), {stage.filename: stage.content}, calibration_artifact is None,
        "one source-selected spreaded discount/index curve pair with aligned par helpers",
        tuple(artifacts),
    )


__all__ = ["build_zero_to_par_cli_bundle"]
