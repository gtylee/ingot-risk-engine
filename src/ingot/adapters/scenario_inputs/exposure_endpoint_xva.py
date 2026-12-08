"""Endpoint CVA/DVA reports for source-bound supplied-path product marks.

This adapter joins existing path marks to the generic exposure kernels. Credit
inputs and netting assignments remain explicit; it does not claim ORE model
calibration, collateral/MPOR, or native XVA parity.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import ExposureFraPricingDiagnostic
from ingot.adapters.scenario_inputs.exposure_fra_paths import ExposureFraPathValues
from ingot.adapters.scenario_inputs.exposure_stochastic_path_types import ExposureStochasticPathValues
from ingot.exposure import (
    CreditInputs,
    DeflatedExposureProfiles,
    ExposureProfiles,
    NettingAssignments,
    TradeMarkCube,
    XvaResult,
    aggregate_exposures,
    aggregate_raw_exposures,
    compute_cva_dva,
    deflate_marks,
    numeraire_paths_from_date_path,
)
from ingot.simulation.domestic_paths import DomesticGaussianPaths


@dataclass(frozen=True, slots=True)
class ExposureEndpointXvaReport:
    """Tidy, provenance-bound uncollateralized endpoint CVA/DVA result."""

    netting_set: str
    raw_profile: ExposureProfiles
    deflated_profile: DeflatedExposureProfiles
    adjustment: XvaResult
    cva_by_interval: tuple[float, ...]
    dva_by_interval: tuple[float, ...]
    credit_provenance: str
    source_digest: str
    identity_digest: str
    scope: str = "supplied_paths_uncollateralized_endpoint_no_mpor"

    def __post_init__(self) -> None:
        if not self.netting_set or not self.credit_provenance:
            raise ValueError("endpoint report needs netting-set and credit provenance")
        if self.raw_profile.identity != self.deflated_profile.identity:
            raise ValueError("raw and deflated report profiles must share scenario identity")
        if self.deflated_profile.dates[0] != self.raw_profile.identity.clock_reference_date:
            raise ValueError("credit profile must begin at the path reference date")
        if any(day not in self.raw_profile.dates for day in self.deflated_profile.dates):
            raise ValueError("credit profile dates must be sampled from the source report grid")
        if len(self.cva_by_interval) != len(self.deflated_profile.dates) - 1:
            raise ValueError("CVA interval amounts must match credit intervals")
        if len(self.dva_by_interval) != len(self.cva_by_interval):
            raise ValueError("DVA interval amounts must match CVA intervals")
        if not np.isfinite((*self.cva_by_interval, *self.dva_by_interval,
                            self.adjustment.cva, self.adjustment.dva)).all():
            raise ValueError("endpoint XVA report values must be finite")
        if (not np.isclose(sum(self.cva_by_interval), self.adjustment.cva,
                           rtol=1e-12, atol=1e-12)
                or not np.isclose(sum(self.dva_by_interval), self.adjustment.dva,
                                  rtol=1e-12, atol=1e-12)):
            raise ValueError("endpoint CVA/DVA totals must equal their dated increments")
        if any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
               for value in (self.source_digest, self.identity_digest)):
            raise ValueError("endpoint XVA report requires SHA-256 provenance")
        if self.scope != "supplied_paths_uncollateralized_endpoint_no_mpor":
            raise ValueError("this adapter only reports supplied-path endpoint CVA/DVA")


def read_ore_netting_assignments(
    portfolio_xml: str | Path,
    trade_ids: tuple[str, ...],
    *,
    expected_sha256: str,
) -> NettingAssignments:
    """Resolve one explicit netting set per trade from a hash-bound ORE portfolio."""
    path = Path(portfolio_xml)
    if path.is_symlink() or not path.is_file():
        raise ValueError("portfolio XML must be a regular, non-symlink file")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("portfolio XML differs from the source valuation")
    root = ET.fromstring(raw)
    if root.tag != "Portfolio":
        raise ValueError("portfolio XML must have a Portfolio root")
    rows: dict[str, str] = {}
    for node in root.findall("./Trade"):
        trade_id = (node.get("id") or "").strip()
        netting = node.findall("./Envelope/NettingSetId")
        if (not trade_id or trade_id in rows or len(netting) != 1
                or not (netting[0].text or "").strip()):
            raise ValueError("each portfolio trade needs a unique ID and one netting set")
        rows[trade_id] = netting[0].text.strip()
    ordered = tuple(trade_ids)
    if not ordered or tuple(rows) != ordered:
        raise ValueError("portfolio trade order and path valuation trade IDs must match exactly")
    return NettingAssignments(ordered, tuple(rows[key] for key in ordered))


def build_endpoint_xva_report(
    values: ExposureStochasticPathValues | ExposureFraPathValues,
    paths: DomesticGaussianPaths,
    assignments: NettingAssignments,
    credit: CreditInputs,
    *,
    netting_set: str,
    fra_source: ExposureFraPricingDiagnostic | None = None,
    quantile: float = 0.95,
) -> ExposureEndpointXvaReport:
    """Aggregate and integrate one resolved netting set on caller-supplied paths.

    Credit dates must occur in the source path grid, starting at as-of. A FRA
    result also requires its source pricing diagnostic for binding checks. FX
    and cap/floor values carry their source path-array fingerprint.
    """
    if not isinstance(paths, DomesticGaussianPaths):
        raise TypeError("typed domestic scenario paths are required")
    if not isinstance(credit, CreditInputs) or not isinstance(assignments, NettingAssignments):
        raise TypeError("explicit CreditInputs and NettingAssignments are required")
    if not isinstance(netting_set, str) or not netting_set.strip():
        raise ValueError("a selected netting set is required")
    if isinstance(values, ExposureStochasticPathValues):
        if (values.identity != paths.identity
                or values.dates != paths.grid.calendar_dates
                or values.model_spec_fingerprint != paths.model_spec_fingerprint
                or values.model_fingerprints != paths.model_fingerprints
                or values.curve_fingerprints != paths.curve_fingerprints):
            raise ValueError("path marks and scenario paths have different identities or grids")
        for trade_id in values.trade_ids:
            values.deflated_gain(trade_id, paths)
        ids = values.trade_ids
        dates, identity = values.dates, values.identity
        marks_by_trade = values.marks_eur
        source_digest = _digest(values.source_sha256)
    elif isinstance(values, ExposureFraPathValues):
        if not isinstance(fra_source, ExposureFraPricingDiagnostic):
            raise ValueError("FRA XVA requires the source pricing diagnostic for provenance")
        values.assert_compatible(fra_source, paths)
        ids = tuple(values.marks_eur)
        dates, identity = values.dates, values.identity
        marks_by_trade = values.marks_eur
        source_digest = values.source_valuation_digest
    else:
        raise TypeError("source-bound FX/cap-floor or FRA path results are required")

    if assignments.trade_ids != ids:
        raise ValueError("netting assignments must cover path trade IDs in source order")
    if netting_set not in assignments.netting_sets:
        raise ValueError(f"selected netting set {netting_set!r} is absent")
    if (identity != paths.identity or identity.base_currency != identity.measure_currency
            or credit.clock_id != paths.grid.model_clock
            or credit.dates[0] != identity.clock_reference_date):
        raise ValueError("path measure, currency, clock, and credit reference date must agree")
    indices = {day: index for index, day in enumerate(dates)}
    if any(day not in indices for day in credit.dates):
        raise ValueError("every credit/default date must be present on the source path grid")

    cube = TradeMarkCube(
        ids, dates,
        tuple(tuple(tuple(float(x) for x in row) for row in marks_by_trade[trade].T)
              for trade in ids),
        identity.base_currency, identity.day_counter, identity.path_ids, identity,
    )
    raw_profile = aggregate_raw_exposures(
        cube, assignments, quantile=quantile)[netting_set]
    credit_indices = tuple(indices[day] for day in credit.dates)
    credit_cube = TradeMarkCube(
        ids, credit.dates,
        tuple(tuple(tuple(float(marks_by_trade[trade][i, path])
                          for i in credit_indices)
                    for path in range(len(identity.path_ids))) for trade in ids),
        identity.base_currency, identity.day_counter, identity.path_ids, identity,
    )
    account = np.exp(paths.log_domestic_account[list(credit_indices)])
    if not np.isfinite(account).all() or np.any(account <= 0):
        raise ValueError("scenario bank-account numeraires must be finite and positive")
    numeraires = numeraire_paths_from_date_path(
        credit.dates, account, clock_id=paths.grid.model_clock, identity=identity)
    discounted = deflate_marks(credit_cube, numeraires)
    profile = aggregate_exposures(discounted, assignments, quantile=quantile)[netting_set]
    adjustment = compute_cva_dva(profile, credit)
    cva_terms = tuple(
        (1.0 - credit.counterparty_recovery) * profile.epe[i]
        * (credit.counterparty_survival[i - 1] - credit.counterparty_survival[i])
        for i in range(1, len(credit.dates)))
    dva_terms = tuple(
        (1.0 - credit.own_recovery) * profile.ene[i]
        * (credit.own_survival[i - 1] - credit.own_survival[i])
        for i in range(1, len(credit.dates)))
    identity_digest = sha256(repr((identity, dates, ids, assignments)).encode()).hexdigest()
    return ExposureEndpointXvaReport(
        netting_set, raw_profile, profile, adjustment, cva_terms, dva_terms,
        credit.provenance, source_digest, identity_digest,
    )


def render_endpoint_xva_csv(report: ExposureEndpointXvaReport) -> str:
    """Render a compact endpoint diagnostic; it is not an ORE report substitute."""
    if not isinstance(report, ExposureEndpointXvaReport):
        raise TypeError("a typed endpoint XVA report is required")
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("NettingSet", "Date", "EPE", "ENE", "PFE",
                     "DeflatedEPE", "DeflatedENE", "CVAIncrement",
                     "DVAIncrement", "Currency", "CreditProvenance", "Scope"))
    credit_index = {day: index for index, day in enumerate(report.deflated_profile.dates)}
    for index, day in enumerate(report.raw_profile.dates):
        credit_row = credit_index.get(day)
        event = credit_row - 1 if credit_row is not None else -1
        writer.writerow((
            report.netting_set, day.isoformat(), report.raw_profile.epe[index],
            report.raw_profile.ene[index], report.raw_profile.pfe[index],
            (report.deflated_profile.epe[credit_row] if credit_row is not None
             else ""),
            (report.deflated_profile.ene[credit_row] if credit_row is not None
             else ""),
            (report.cva_by_interval[event] if 0 <= event < len(report.cva_by_interval) else ""),
            (report.dva_by_interval[event] if 0 <= event < len(report.dva_by_interval) else ""),
            report.raw_profile.currency, report.credit_provenance, report.scope,
        ))
    return stream.getvalue()


def _digest(rows: tuple[tuple[str, str], ...]) -> str:
    if not rows or any(len(digest) != 64 for _, digest in rows):
        raise ValueError("source-bound path results must include SHA-256 input provenance")
    return sha256(repr(tuple(sorted(rows))).encode("utf-8")).hexdigest()


__all__ = [
    "ExposureEndpointXvaReport", "build_endpoint_xva_report",
    "read_ore_netting_assignments", "render_endpoint_xva_csv",
]
