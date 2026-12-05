"""Source-bound XVA post-processing for ORE Examples/MinimalSetup.

The input is a EUR :class:`DiscountedMarkCube`: path values already carry the
scenario-numeraire weighting required by the XVA lane. This module aggregates
and reports them without applying another deflator. It implements only the
original inactive-CSA, zero-MPOR case at ORE commit
``bf423b2bfe863914618ff8062a28c58038a0d0ab``.

The source XML requests 1,000 simulation paths. The retained historical raw
cube contains 50 future paths and a separate time-zero value; its comparisons
are diagnostics and do not satisfy the requested sample count.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import calendar
import csv
from hashlib import sha256
from io import StringIO
import math

from ingot.exposure.kernels import (CreditInputs, DeflatedExposureProfiles,
                                    DiscountedMarkCube, NettingAssignments,
                                    aggregate_exposures, compute_cva_dva)


ORE_MINIMAL_SETUP_COMMIT = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
ASOF = date(2016, 2, 5)
TRADE_MATURITY = date(2036, 3, 3)

MINIMAL_SETUP_INPUT_SHA256 = (
    ("conventions.xml", "0df963e4eb840944a7a1c4e8a48f11840cf56f52cccf111863cb7fef3c881f62"),
    ("curveconfig.xml", "3570f2ab573292cc58311ba88c9f0c50972c6925614217984ec79fe659a01022"),
    ("fixings_20160205.txt", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("market_20160205_flat.txt", "8fcf97652cf938b692a777c05525d8664d46ab6cb1a973ececce4dfd5d66b85a"),
    ("netting.xml", "d9d417a2fdde485d22c31a255225b885bbc6e20d8a4043c2e623f99f1a761c34"),
    ("ore.xml", "5e40e2e3ba2e130bede875567ca9ad906c61fd7af26d4eed1cf71cb145d8079a"),
    ("portfolio_swap.xml", "2be22ae603855aad976c04e9e45ccee473c7e9a17a78f0c70679f9bf32fe976e"),
    ("pricingengine.xml", "f9b9a6e13cd853c38dc2badf83af764134eee8ed8c791ca4daa3c5e77c5a64ba"),
    ("simulation.xml", "da10df8fa5f86244f66a327039f04db61d67e9bea7a9281869a9e48cff13e03c"),
    ("todaysmarket.xml", "782a7b6a9bc7ee6ef9fe2bdf586a84ba9824f84d54634d379056749e811d44d3"),
)

NETTING_EXPOSURE_COLUMNS = (
    "#NettingSet", "Date", "Time", "EPE", "ENE", "PFE", "ExpectedCollateral",
    "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
)
TRADE_EXPOSURE_COLUMNS = (
    "#TradeId", "Date", "Time", "EPE", "ENE", "AllocatedEPE", "AllocatedENE",
    "PFE", "BaselEE", "BaselEEE", "TimeWeightedBaselEPE", "TimeWeightedBaselEEPE",
)
XVA_COLUMNS = (
    "#TradeId", "NettingSetId", "CVA", "DVA", "FBA", "FCA", "FBAexOwnSP",
    "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP", "COLVA", "MVA", "OurKVACCR",
    "TheirKVACCR", "OurKVACVA", "TheirKVACVA", "CollateralFloor", "AllocatedCVA",
    "AllocatedDVA", "AllocationMethod", "BaselEPE", "BaselEEPE",
)


@dataclass(frozen=True, slots=True)
class MinimalSetupSource:
    """Pinned inputs and the requested original MinimalSetup settings."""

    source_commit: str = ORE_MINIMAL_SETUP_COMMIT
    input_sha256: tuple[tuple[str, str], ...] = MINIMAL_SETUP_INPUT_SHA256
    requested_samples: int = 1000
    trade_id: str = "Swap_20y"
    counterparty: str = "CPTY_A"
    netting_set: str = "CPTY_A"
    cva_enabled: bool = True
    dva_enabled: bool = False
    dva_name: str = "BANK"
    active_csa: bool = False
    mpor_period: str = "0W"
    base_currency: str = "EUR"
    discount_curve_id: str = "Yield/EUR/EUR1D"
    quantile: float = 0.95

    def __post_init__(self) -> None:
        hashes = tuple(sorted(tuple(x) for x in self.input_sha256))
        if (self.source_commit != ORE_MINIMAL_SETUP_COMMIT
                or hashes != MINIMAL_SETUP_INPUT_SHA256
                or self.requested_samples != 1000
                or self.trade_id != "Swap_20y"
                or self.counterparty != "CPTY_A"
                or self.netting_set != "CPTY_A"
                or self.cva_enabled is not True or self.dva_enabled is not False
                or self.dva_name != "BANK" or self.active_csa is not False
                or self.mpor_period != "0W" or self.base_currency != "EUR"
                or self.discount_curve_id != "Yield/EUR/EUR1D"
                or self.quantile != 0.95):
            raise ValueError("only the pinned MinimalSetup inactive-CSA, zero-MPOR request is supported")
        object.__setattr__(self, "input_sha256", hashes)


MINIMAL_SETUP_SOURCE = MinimalSetupSource()


@dataclass(frozen=True, slots=True)
class MinimalSetupPathOutput:
    """Exact source-tagged input seam for an already once-weighted EUR path cube."""

    cube: DiscountedMarkCube
    source: MinimalSetupSource = MINIMAL_SETUP_SOURCE

    def __post_init__(self) -> None:
        if not isinstance(self.cube, DiscountedMarkCube):
            raise TypeError("MinimalSetup path output must wrap a DiscountedMarkCube")
        if (self.source != MINIMAL_SETUP_SOURCE or self.cube.trade_ids != ("Swap_20y",)
                or self.cube.currency != "EUR" or self.cube.identity.base_currency != "EUR"
                or self.cube.identity.measure_currency != "EUR"
                or self.cube.identity.clock_reference_date != ASOF or self.cube.dates[0] != ASOF):
            raise ValueError("path output is not bound to the pinned MinimalSetup EUR swap inputs")

    @property
    def cube_sha256(self) -> str:
        return _path_cube_sha256(self.cube)


@dataclass(frozen=True, slots=True)
class MinimalSetupCreditCurves:
    """Date-sampled default curves with their source-selected ORE identities."""

    values: CreditInputs
    source: MinimalSetupSource = MINIMAL_SETUP_SOURCE
    counterparty_name: str = "CPTY_A"
    counterparty_curve_id: str = "CPTY_A_SR_EUR"
    counterparty_quote_key: str = "HAZARD_RATE/RATE/CPTY_A/SR/EUR/1Y"
    counterparty_quote: float = 0.01
    counterparty_recovery_quote_key: str = "RECOVERY_RATE/RATE/CPTY_A/SR/EUR"
    own_name: str = "BANK"
    own_curve_id: str = "BANK_SR_EUR"
    own_quote_key: str = "CDS/CREDIT_SPREAD/BANK/SR/EUR/1Y"
    own_quote: float = 0.01
    own_recovery_quote_key: str = "RECOVERY_RATE/RATE/BANK/SR/EUR"

    def __post_init__(self) -> None:
        if (self.source != MINIMAL_SETUP_SOURCE
                or self.counterparty_name != "CPTY_A"
                or self.counterparty_curve_id != "CPTY_A_SR_EUR"
                or self.counterparty_quote_key != "HAZARD_RATE/RATE/CPTY_A/SR/EUR/1Y"
                or self.counterparty_quote != 0.01
                or self.counterparty_recovery_quote_key != "RECOVERY_RATE/RATE/CPTY_A/SR/EUR"
                or self.own_name != "BANK" or self.own_curve_id != "BANK_SR_EUR"
                or self.own_quote_key != "CDS/CREDIT_SPREAD/BANK/SR/EUR/1Y"
                or self.own_quote != 0.01
                or self.own_recovery_quote_key != "RECOVERY_RATE/RATE/BANK/SR/EUR"):
            raise ValueError("credit curves do not match the pinned MinimalSetup counterparty/own selection")
        if (self.values.counterparty_recovery != 0.4
                or self.values.own_recovery != 0.4):
            raise ValueError("MinimalSetup counterparty and own recovery quotes must both be 40%")


@dataclass(frozen=True, slots=True)
class MinimalSetupDiscountFactors:
    """Source EUR1D discount factors used by the Basel exposure columns."""

    dates: tuple[date, ...]
    values: tuple[float, ...]
    source: MinimalSetupSource = MINIMAL_SETUP_SOURCE
    curve_id: str = "Yield/EUR/EUR1D"
    currency: str = "EUR"

    def __post_init__(self) -> None:
        dates = tuple(self.dates)
        values = tuple(float(x) for x in self.values)
        if (self.source != MINIMAL_SETUP_SOURCE or self.curve_id != "Yield/EUR/EUR1D"
                or self.currency.upper() != "EUR" or not dates or len(values) != len(dates)
                or dates[0] != ASOF or any(type(x) is not date for x in dates)
                or any(a >= b for a, b in zip(dates, dates[1:]))
                or not math.isclose(values[0], 1.0, rel_tol=0.0, abs_tol=1e-12)
                or any(not math.isfinite(x) or x <= 0 for x in values)):
            raise ValueError("MinimalSetup requires finite EUR1D discount factors on its exact date grid")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "currency", "EUR")


@dataclass(frozen=True, slots=True)
class OreCsvTable:
    """A fixed-width ORE report table, with the first column marked as its key."""

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    precision: tuple[int | None, ...]

    def __post_init__(self) -> None:
        columns = tuple(self.columns)
        rows = tuple(tuple(row) for row in self.rows)
        precision = tuple(self.precision)
        if (not columns or not columns[0].startswith("#") or len(precision) != len(columns)
                or not rows or any(len(row) != len(columns) for row in rows)):
            raise ValueError("ORE report rows must match a non-empty keyed column schema")
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "precision", precision)

    def to_csv(self) -> str:
        stream = StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(self.columns)
        for row in self.rows:
            rendered = []
            for value, precision in zip(row, self.precision):
                if value is None:
                    rendered.append("#N/A")
                elif isinstance(value, date):
                    rendered.append(value.isoformat())
                elif isinstance(value, float) and precision is not None:
                    rendered.append(f"{value:.{precision}f}")
                else:
                    rendered.append(str(value))
            writer.writerow(rendered)
        return stream.getvalue()


@dataclass(frozen=True, slots=True)
class MinimalSetupXvaOutput:
    profile: DeflatedExposureProfiles
    netting_exposure_report: OreCsvTable
    trade_exposure_report: OreCsvTable
    xva_report: OreCsvTable
    cva: float
    dva: float
    requested_samples: int
    actual_samples: int
    sample_count_status: str
    source_commit: str
    source_input_sha256: tuple[tuple[str, str], ...]
    path_cube_sha256: str
    csa_active: bool = False
    mpor_period: str = "0W"
    counterparty_curve_id: str = "CPTY_A_SR_EUR"
    own_curve_id: str = "BANK_SR_EUR"
    deflation_count: int = 1


def _actual_actual_isda(start: date, end: date) -> float:
    if end < start:
        raise ValueError("date grid cannot precede the valuation date")
    result = 0.0
    cursor = start
    while cursor < end:
        boundary = date(cursor.year + 1, 1, 1)
        stop = min(boundary, end)
        result += (stop - cursor).days / (366.0 if calendar.isleap(cursor.year) else 365.0)
        cursor = stop
    return result


def _path_cube_sha256(cube: DiscountedMarkCube) -> str:
    digest = sha256()
    for value in (cube.identity.run_id, cube.currency, cube.clock_id,
                  cube.identity.base_currency, cube.identity.measure_currency,
                  cube.identity.measure, cube.identity.clock_reference_date.isoformat(),
                  cube.identity.day_counter, *cube.trade_ids,
                  *(d.isoformat() for d in cube.dates)):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    for path_id in cube.path_ids:
        digest.update(type(path_id).__name__.encode("ascii"))
        digest.update(b":")
        digest.update(repr(path_id).encode("utf-8"))
        digest.update(b"\0")
    for trade in cube.values:
        for path in trade:
            for value in path:
                digest.update(float(value).hex().encode("ascii"))
                digest.update(b"\0")
    return digest.hexdigest()


def _exposure_rows(profile: DeflatedExposureProfiles, discount: MinimalSetupDiscountFactors,
                   initial_npv: float) -> tuple[tuple[object, ...], ...]:
    dates = profile.dates
    times = tuple(_actual_actual_isda(ASOF, day) for day in dates)
    basel_ee = tuple(profile.epe[i] / discount.values[i] for i in range(len(dates)))
    basel_eee = []
    running_max = 0.0
    for value in basel_ee:
        running_max = max(running_max, value)
        basel_eee.append(running_max)

    time_weighted_epe = [profile.epe[0]]
    time_weighted_eepe = [profile.epe[0]]
    weighted_epe = weighted_eepe = 0.0
    for i in range(1, len(dates)):
        if dates[i] <= TRADE_MATURITY:
            dt = times[i] - times[i - 1]
            weighted_epe += basel_ee[i] * dt
            weighted_eepe += basel_eee[i] * dt
            time_weighted_epe.append(weighted_epe / times[i])
            time_weighted_eepe.append(weighted_eepe / times[i])
        else:
            # ORE's time-weighted Basel vectors are zero after netting-set maturity.
            time_weighted_epe.append(0.0)
            time_weighted_eepe.append(0.0)

    rows = []
    for i, day in enumerate(dates):
        rows.append((
            "CPTY_A", day, times[i], profile.epe[i], profile.ene[i], profile.pfe[i],
            initial_npv if i == 0 else 0.0, basel_ee[i], basel_eee[i],
            time_weighted_epe[i], time_weighted_eepe[i],
        ))
    return tuple(rows)


def postprocess_minimal_setup(
    path_output: MinimalSetupPathOutput,
    credit_curves: MinimalSetupCreditCurves,
    discount_factors: MinimalSetupDiscountFactors,
) -> MinimalSetupXvaOutput:
    """Aggregate the exact EUR once-weighted path cube and emit MinimalSetup reports.

    The source has an inactive CSA and zero MPOR, so ORE uses same-date default
    values with no collateral or gap-flow adjustment. CVA uses the trade's
    counterparty curve. Although ``dva=N``, ORE's CVA-enabled post-processor
    still calculates DVA when ``dvaName=BANK`` is supplied; the XVA report
    includes that DVA value. This function mirrors that report contract.
    """
    if not isinstance(path_output, MinimalSetupPathOutput):
        raise TypeError("MinimalSetup post-processing requires a source-bound MinimalSetupPathOutput")
    cube, source = path_output.cube, path_output.source
    if source != MINIMAL_SETUP_SOURCE or credit_curves.source != source:
        raise ValueError("MinimalSetup source commit and raw input hashes must match the pinned source")
    if (cube.trade_ids != (source.trade_id,) or cube.currency != "EUR"
            or cube.identity.base_currency != "EUR" or cube.identity.measure_currency != "EUR"
            or cube.identity.clock_reference_date != ASOF or cube.dates[0] != ASOF):
        raise ValueError("path cube must be the source Swap_20y EUR run on the pinned as-of date")
    if (credit_curves.values.dates != cube.dates
            or credit_curves.values.clock_id != cube.identity.day_counter):
        raise ValueError("source credit survival profiles must match the path dates and clock")
    if discount_factors.dates != cube.dates or discount_factors.currency != cube.currency:
        raise ValueError("EUR1D discount factors must match the path date grid")
    if any(not math.isclose(x, cube.values[0][0][0], rel_tol=0.0, abs_tol=1e-12)
           for x in (path[0] for path in cube.values[0])):
        raise ValueError("the MinimalSetup time-zero NPV must be identical across scenario paths")

    assignments = NettingAssignments((source.trade_id,), (source.netting_set,))
    profile = aggregate_exposures(cube, assignments, quantile=source.quantile)[source.netting_set]
    xva = compute_cva_dva(profile, credit_curves.values)
    initial_npv = cube.values[0][0][0]
    exposure_rows = _exposure_rows(profile, discount_factors, initial_npv)
    basel_cutoff = date(ASOF.year + 1, ASOF.month, ASOF.day) + timedelta(days=4)
    while basel_cutoff.weekday() >= 5:
        basel_cutoff += timedelta(days=1)
    eligible = [i for i, day in enumerate(profile.dates) if day <= basel_cutoff]
    if not eligible:
        raise ValueError("MinimalSetup path grid has no Basel exposure observation")
    xva_basel_epe = float(exposure_rows[eligible[-1]][9])
    xva_basel_eepe = float(exposure_rows[eligible[-1]][10])

    netting_table = OreCsvTable(
        NETTING_EXPOSURE_COLUMNS, exposure_rows,
        (None, None, 6, 2, 2, 2, 2, 2, 2, 2, 2),
    )
    trade_rows = tuple(
        (source.trade_id, row[1], row[2], row[3], row[4], 0.0, 0.0,
         row[5], row[7], row[8], row[9], row[10])
        for row in exposure_rows
    )
    trade_table = OreCsvTable(
        TRADE_EXPOSURE_COLUMNS, trade_rows,
        (None, None, 6, 0, 0, 0, 0, 0, 0, 0, 2, 2),
    )

    aggregate_row = (
        "", source.netting_set, xva.cva, xva.dva,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, xva.cva, xva.dva, "None", xva_basel_epe, xva_basel_eepe,
    )
    trade_xva_row = (
        source.trade_id, source.netting_set, xva.cva, xva.dva,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None, None, None, None, None, None,
        0.0, 0.0, "None", xva_basel_epe, xva_basel_eepe,
    )
    xva_table = OreCsvTable(XVA_COLUMNS, (aggregate_row, trade_xva_row),
                            (None, None, *(2 for _ in range(17)), None, 2, 2))
    actual_samples = len(cube.path_ids)
    return MinimalSetupXvaOutput(
        profile, netting_table, trade_table, xva_table, xva.cva, xva.dva,
        source.requested_samples, actual_samples,
        "SAMPLE_COUNT_MATCH" if actual_samples == source.requested_samples
        else "DIAGNOSTIC_ONLY_SAMPLE_COUNT_MISMATCH",
        source.source_commit, source.input_sha256, path_output.cube_sha256,
    )
