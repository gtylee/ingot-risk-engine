"""Build the complete supported MinimalSetup default market report from raw inputs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import isfinite
from pathlib import Path

import QuantLib as ql

from ingot.adapters.minimal_setup_market import (
    MinimalSetupEurClosure,
    MinimalSetupRunMarketContext,
    build_minimal_setup_eur_closure,
)
from ingot.adapters.minimal_setup_market import (
    MinimalSetupGbpFxClosure,
    build_minimal_setup_gbp_fx_closure,
)
from ingot.reports.market_calibration import (
    YieldCalibration, render_yield_calibration_report,
)
from ingot.reports.market_calibration_full import (
    combine_calibration_reports, render_calibration_cashflows,
)
from ingot.reports.market_calibration_vols import (
    VolatilityCalibrationObject, render_volatility_calibration_rows,
)
from ingot.adapters.report_inputs.minimal_setup_calibration_manifest import MinimalCalibrationManifest
from ingot.adapters.report_inputs.minimal_setup_volatility import (
    build_minimal_setup_volatility_calibration_objects,
)
from ingot.adapters.minimal_setup_request import MinimalSetupRequest


_REPORT_PERIODS = (
    ql.Period(1, ql.Weeks), ql.Period(2, ql.Weeks), ql.Period(3, ql.Months),
    ql.Period(6, ql.Months), ql.Period(9, ql.Months), ql.Period(1, ql.Years),
    ql.Period(2, ql.Years), ql.Period(3, ql.Years), ql.Period(5, ql.Years),
    ql.Period(7, ql.Years), ql.Period(10, ql.Years), ql.Period(15, ql.Years),
    ql.Period(20, ql.Years), ql.Period(30, ql.Years),
)


@dataclass(frozen=True, slots=True)
class SourceBoundYieldCalibration:
    """A rendered direct-zero curve retaining its actual source closure."""

    curve: YieldCalibration
    source: object

    def __post_init__(self) -> None:
        if not isinstance(self.curve, YieldCalibration):
            raise ValueError("source-bound yield calibration requires a typed curve")
        asof, source_curve, ids, values, residuals, hashes = _source_curve_evidence(
            self.source, self.curve.curve_id)
        expected_currency = "EUR" if self.curve.curve_id.startswith("EUR") else "GBP"
        if self.curve.currency != expected_currency:
            raise ValueError("source-bound yield currency differs from selected curve")
        if self.curve.helpers:
            raise ValueError("MinimalSetup direct-zero curves cannot contain rate helpers")
        qasof = ql.Date(asof.day, asof.month, asof.year)
        expected_dates = tuple(qasof + period for period in _REPORT_PERIODS)
        expected_py_dates = tuple(date(qd.year(), int(qd.month()), qd.dayOfMonth())
                                  for qd in expected_dates)
        if self.curve.pillar_dates != expected_py_dates:
            raise ValueError("source-bound yield report dates differ from ORE defaults")
        expected = (
            tuple(float(source_curve.timeFromReference(qd)) for qd in expected_dates),
            tuple(float(source_curve.zeroRate(qd, source_curve.dayCounter(), ql.Continuous).rate())
                  for qd in expected_dates),
            tuple(float(source_curve.discount(qd)) for qd in expected_dates),
        )
        supplied = (self.curve.times, self.curve.zero_rates, self.curve.discount_factors)
        if self.curve.day_counter != source_curve.dayCounter().name() or any(
                len(left) != len(right) or any(abs(a - b) > 1e-13 for a, b in zip(left, right))
                for left, right in zip(supplied, expected)):
            raise ValueError("source-bound yield values differ from actual raw-built curve")
        index_name, forward_rates = _index_forward_rates(
            self.source, self.curve.curve_id, source_curve, expected_dates)
        if (self.curve.forward_index != index_name
                or self.curve.forward_rates != forward_rates):
            raise ValueError("source-bound index forward rates differ from selected curve and fixing dates")
        if (not ids or len(set(ids)) != len(ids) or len(values) != len(ids)
                or len(residuals) != len(ids)
                or any(not isfinite(value) for value in values + residuals)
                or any(abs(value) > 1e-10 for value in residuals)
                or not hashes or any(len(digest) != 64 for _, digest in hashes)):
            raise ValueError("source-bound direct-zero quote and repricing evidence is incomplete")

    @property
    def source_quote_ids(self) -> tuple[str, ...]:
        return _source_curve_evidence(self.source, self.curve.curve_id)[2]

    @property
    def source_quote_values(self) -> tuple[float, ...]:
        return _source_curve_evidence(self.source, self.curve.curve_id)[3]

    @property
    def independent_residuals(self) -> tuple[float, ...]:
        return _source_curve_evidence(self.source, self.curve.curve_id)[4]

    @property
    def source_hashes(self) -> tuple[tuple[str, str], ...]:
        return _source_curve_evidence(self.source, self.curve.curve_id)[5]

    @property
    def recipe(self) -> str:
        return "direct-zero"


@dataclass(frozen=True, slots=True)
class MinimalSetupDefaultCalibrationReports:
    market_calibration_csv: str
    helper_cashflows_csv: str
    yield_curves: tuple[SourceBoundYieldCalibration, ...]
    volatility_objects: tuple[VolatilityCalibrationObject, ...]
    manifest: MinimalCalibrationManifest


def _source_curve_evidence(source: object, curve_id: str):
    if isinstance(source, MinimalSetupEurClosure):
        if curve_id == "EUR1D":
            curve = source.market.discount_curves["EUR"]
        elif curve_id == "EUR6M":
            curve = source.market.forwarding_curves["EUR-EURIBOR-6M"]
        else:
            raise ValueError(f"EUR source closure does not contain {curve_id}")
        selected = tuple(source.snapshot.curve_quotes.get(curve_id, ()))
        values = dict(source.snapshot.quote_values)
        residual_map = dict(source.quote_residuals)
        ids = tuple(key for key, _ in selected)
        if any(values.get(key) != value for key, value in selected):
            raise ValueError("selected curve quote differs from raw EUR snapshot")
        source_hashes = dict(source.source_hashes)
        snapshot_hashes = dict(source.snapshot.source_sha256)
        source_file_keys = {
            "curve_config_file": "curveconfig.xml",
            "conventions_file": "conventions.xml",
            "market_config_file": "todaysmarket.xml",
            "market_data_file": "market_20160205_flat.txt",
        }
        selected_role = source.snapshot.selected_market_role
        provenance = tuple(item for item in source.market.provenance.values()
                           if item.get("curve_id") == curve_id)
        expected_reference = f"Yield/EUR/{curve_id}"
        expected_objects = set()
        if selected_role is not None:
            for section in ("DiscountingCurves", "IndexForwardingCurves"):
                mapping = selected_role.objects.get(section)
                if mapping is not None:
                    expected_objects.update(
                        (mapping.selected_id, mapping.source_ids[key], reference)
                        for key, reference in mapping.values.items()
                        if reference == expected_reference)
        convention = source.snapshot.curve_specs[curve_id].zero_convention
        if (not provenance or not expected_objects or convention is None
                or any(source_hashes.get(filename) != snapshot_hashes.get(key)
                       or not snapshot_hashes.get(key)
                       for key, filename in source_file_keys.items())
                or any(set(item.get("quote_ids", ())) != set(ids)
                       or item.get("recipe") != "direct-zero"
                       or item.get("source_sha256") != snapshot_hashes
                       or item.get("market_role") != selected_role.role
                       or item.get("requested_configuration") != selected_role.requested_configuration
                       or item.get("selected_configuration") != source.resolved_configuration
                       or item.get("object_reference") != expected_reference
                       or item.get("curve_currency") != "EUR"
                       or item.get("zero_convention_id") != convention.identifier
                       or (item.get("object_configuration"), item.get("object_source"),
                           item.get("object_reference")) not in expected_objects
                       for item in provenance)):
            raise ValueError("EUR raw market provenance does not bind quote and source files")
        asof = source.snapshot.asof
        hashes = source.source_hashes
    elif isinstance(source, MinimalSetupGbpFxClosure):
        if curve_id == "GBP1D":
            curve = source.gbp1d
            quote_id = "ZERO/RATE/GBP/GBP1D/A365F/1Y"
        elif curve_id == "GBP6M":
            curve = source.gbp6m
            quote_id = "ZERO/RATE/GBP/GBP6M/A365F/1Y"
        else:
            raise ValueError(f"GBP source closure does not contain {curve_id}")
        values = dict(source.quote_values)
        residual_map = dict(source.quote_residuals)
        ids = (quote_id,)
        asof = source.asof
        hashes = source.source_hashes
    else:
        raise ValueError("actual MinimalSetup raw source closure is required")
    if not ids or any(key not in values for key in ids) or any(key not in residual_map for key in ids):
        raise ValueError(f"selected raw quotes or independent repricing missing for {curve_id}")
    return (asof, curve, ids, tuple(float(values[key]) for key in ids),
            tuple(float(residual_map[key]) for key in ids), tuple(hashes))


def _curve_report(source: object, curve_id: str, ccy: str) -> SourceBoundYieldCalibration:
    asof, curve, _, _, _, _ = _source_curve_evidence(source, curve_id)
    if curve.referenceDate() != ql.Date(asof.day, asof.month, asof.year):
        raise ValueError(f"source curve clock differs from MinimalSetup as-of for {curve_id}")
    qasof = ql.Date(asof.day, asof.month, asof.year)
    qdates = tuple(qasof + period for period in _REPORT_PERIODS)
    dates = tuple(date(d.year(), int(d.month()), d.dayOfMonth()) for d in qdates)
    index_name, forward_rates = _index_forward_rates(source, curve_id, curve, qdates)
    info = YieldCalibration(
        curve_id, ccy, curve.dayCounter().name(), dates,
        tuple(float(curve.timeFromReference(d)) for d in qdates),
        tuple(float(curve.zeroRate(d, curve.dayCounter(), ql.Continuous).rate()) for d in qdates),
        tuple(float(curve.discount(d)) for d in qdates), (), forward_rates, index_name,
    )
    return SourceBoundYieldCalibration(info, source)


def _index_forward_rates(source: object, curve_id: str, curve, pillars):
    """Compute the selected ORE index's forecast fixing at each report pillar."""
    if curve_id == "EUR6M" and isinstance(source, MinimalSetupEurClosure):
        provenance = source.market.provenance.get("forward:EUR-EURIBOR-6M", {})
        selected_role = source.snapshot.selected_market_role
        if (provenance.get("curve_id") != "EUR6M"
                or provenance.get("source_sha256") != dict(source.snapshot.source_sha256)
                or selected_role is None
                or provenance.get("market_role") != selected_role.role
                or provenance.get("requested_configuration") != selected_role.requested_configuration
                or provenance.get("selected_configuration") != source.resolved_configuration
                or provenance.get("object_reference") != "Yield/EUR/EUR6M"
                or provenance.get("curve_currency") != "EUR"
                or curve is not source.market.forwarding_curves.get("EUR-EURIBOR-6M")):
            raise ValueError("EUR6M forward index is not bound to the selected raw curve")
        index_name = "EUR-EURIBOR-6M"
        index = ql.Euribor6M(ql.YieldTermStructureHandle(curve))
    elif curve_id == "GBP6M" and isinstance(source, MinimalSetupGbpFxClosure):
        roles = dict(source.named_roles)
        if (source.selected_configuration != "default"
                or roles.get("forward:GBP-LIBOR-3M") != "Yield/GBP/GBP6M"
                or roles.get("forward:GBP-LIBOR-6M") != "Yield/GBP/GBP6M"
                or curve is not source.gbp6m):
            raise ValueError("GBP6M selected LIBOR index is not bound to the raw curve")
        # ORE iterates the index mapping in key order and deduplicates the
        # shared curve, so GBP-LIBOR-3M is the index attached to GBP6M first.
        index_name = "GBP-LIBOR-3M"
        index = ql.GBPLibor(ql.Period(3, ql.Months), ql.YieldTermStructureHandle(curve))
    else:
        if curve_id in {"EUR6M", "GBP6M"}:
            raise ValueError(f"selected index curve {curve_id} lacks source-bound index metadata")
        return None, None

    rates = []
    asof = source.snapshot.asof if isinstance(source, MinimalSetupEurClosure) else source.asof
    settings = ql.Settings.instance()
    previous_evaluation_date = settings.evaluationDate
    try:
        # Native ORE has the process as-of date installed while calling
        # IborIndex::fixing; scope that same clock locally and always restore it.
        settings.evaluationDate = ql.Date(asof.day, asof.month, asof.year)
        for pillar in pillars:
            fixing_date = index.fixingCalendar().adjust(pillar, ql.Preceding)
            rates.append(float(index.fixing(fixing_date)))
    finally:
        settings.evaluationDate = previous_evaluation_date
    return index_name, tuple(rates)


def build_minimal_setup_default_yield_calibrations(
    engine_input: str | Path | MinimalSetupRequest,
    gbp_input: str | Path | None = None,
    *, market_context: MinimalSetupRunMarketContext | None = None,
) -> tuple[SourceBoundYieldCalibration, ...]:
    """Build four selected direct-zero curves from their actual raw snapshots."""
    request = engine_input if isinstance(engine_input, MinimalSetupRequest) else None
    if request is not None:
        if gbp_input is not None:
            raise ValueError("a resolved request is the complete yield calibration source contract")
        request.validate_source_files()
        engine = gbp = request
    else:
        if gbp_input is None:
            raise ValueError("EUR and GBP raw source roots are required")
        engine, gbp = Path(engine_input), Path(gbp_input)
    if market_context is not None:
        if request is None:
            raise ValueError("run-scoped MinimalSetup market context requires its resolved request")
        market_context.validate(request)
        calibration = market_context.role("lgmcalibration")
        eur, gbp_closure = calibration.eur, calibration.gbp_fx
    else:
        eur = build_minimal_setup_eur_closure(
            engine, market_role_name="lgmcalibration" if request is not None else "pricing")
        gbp_closure = build_minimal_setup_gbp_fx_closure(
            gbp, market_role_name="lgmcalibration" if request is not None else "pricing")
    if eur.snapshot.asof != gbp_closure.asof:
        raise ValueError("MinimalSetup EUR and GBP source snapshots have different dates")
    if request is None and any((engine / filename).read_bytes() != (gbp / filename).read_bytes()
           for filename in ("todaysmarket.xml", "curveconfig.xml", "conventions.xml",
                            "market_20160205_flat.txt")):
        raise ValueError("MinimalSetup EUR and GBP market inputs are not the same raw source")

    result = tuple(_curve_report(source, curve_id, ccy) for source, curve_id, ccy in (
        (eur, "EUR1D", "EUR"), (gbp_closure, "GBP1D", "GBP"),
        (eur, "EUR6M", "EUR"), (gbp_closure, "GBP6M", "GBP")))
    if tuple(item.curve.curve_id for item in result) != ("EUR1D", "GBP1D", "EUR6M", "GBP6M"):
        raise ValueError("MinimalSetup direct-zero report curve order differs from source selection")
    return result


def build_minimal_setup_default_calibration_reports(
    engine_input: str | Path | MinimalSetupRequest,
    gbp_input: str | Path | None = None,
    *, market_context: MinimalSetupRunMarketContext | None = None,
) -> MinimalSetupDefaultCalibrationReports:
    """Render both native market-calibration files from pinned raw source data."""
    request = engine_input if isinstance(engine_input, MinimalSetupRequest) else None
    if request is not None:
        if gbp_input is not None:
            raise ValueError("a resolved request is the complete calibration source contract")
        request.validate_source_files()
        market_config = request.files["todaysmarket.xml"].read_bytes()
    else:
        if gbp_input is None:
            raise ValueError("EUR and GBP raw source roots are required")
        engine = Path(engine_input)
        market_config = (engine / "todaysmarket.xml").read_bytes()
    manifest = MinimalCalibrationManifest.from_raw_todaysmarket(market_config)
    yields = build_minimal_setup_default_yield_calibrations(
        engine_input, gbp_input, market_context=market_context)
    vols = build_minimal_setup_volatility_calibration_objects(
        engine_input, None if request else gbp_input, market_context=market_context)
    yield_map = {item.curve.curve_id: item for item in yields}
    vol_map_fx = {item.market_object_id: item for item in vols if item.market_object_type == "fxVol"}
    vol_map_ir = {item.market_object_id: item for item in vols if item.market_object_type == "irVol"}
    direct_zero_ids = tuple(item.curve.curve_id for item in yields if item.recipe == "direct-zero")
    helper_map = {curve_id: () for curve_id in direct_zero_ids}
    # Every MinimalSetup source segment is direct-zero, so native ORE stores no
    # RateHelperData and writes only the helper cash-flow report header.
    if set(direct_zero_ids) != set(manifest.yield_curve_ids):
        raise ValueError("unexpected MinimalSetup helper-bearing curve requires full helper rows")
    manifest.require_complete(yield_metadata=yield_map,
                              fx_vol_metadata=vol_map_fx, ir_vol_metadata=vol_map_ir,
                              helper_cashflows=helper_map)
    yield_csv = render_yield_calibration_report(
        tuple(yield_map[key].curve for key in manifest.yield_curve_ids),
        required_curve_ids=manifest.yield_curve_ids)
    vol_csv = render_volatility_calibration_rows(vols,
        required_fx_ids=manifest.fx_vol_ids, required_ir_ids=manifest.ir_vol_ids)
    market_csv = combine_calibration_reports((yield_csv, vol_csv),
        ("MarketObjectType", "MarketObjectId", "ResultId", "ResultKey1",
         "ResultKey2", "ResultKey3", "ResultType", "ResultValue"))
    cashflow_csv = render_calibration_cashflows(
        (), required_curve_ids=manifest.yield_curve_ids, empty_curve_ids=direct_zero_ids)
    return MinimalSetupDefaultCalibrationReports(market_csv, cashflow_csv,
                                                  yields, vols, manifest)
