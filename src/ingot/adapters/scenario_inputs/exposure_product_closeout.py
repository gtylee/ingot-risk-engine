"""Adapt source-priced CCS/FRA path results to the generic CSA closeout kernel.

The adapter preserves raw base-currency marks and paid cashflows. It does not
resolve an inactive CSA, convert collateral currency, or infer accumulation
factors from market rates. The caller supplies the selected CSA terms and the
matching scenario numeraire paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np

from ingot.adapters.scenario_inputs.exposure_ccs_path_types import ExposureCCSPathValues
from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import ExposureFraPricingDiagnostic
from ingot.adapters.scenario_inputs.exposure_fra_paths import ExposureFraPathValues
from ingot.collateral import (
    CsaTerms, CloseoutSchedule, GapCashflowAccumulationFactors, GapCashflowPaths,
    MarginEventSchedule, PaidCashflowLedger, CollateralizedCloseoutPaths,
    MporCashFlowMode, accumulate_gap_cashflows, collateralized_closeout_from_raw_marks,
)
from ingot.exposure import (NettingAssignments, NumerairePaths, TradeMarkCube,
                            numeraire_paths_from_date_path)
from ingot.products.ccs import CCSContractBook
from ingot.simulation.domestic_paths import DOMESTIC_BANK_ACCOUNT, DomesticGaussianPaths


@dataclass(frozen=True, slots=True)
class ExposureProductCloseoutInputs:
    """One source-bound raw trade cube and paid ledger for a named netting set."""

    netting_set: str
    marks: TradeMarkCube
    assignments: NettingAssignments
    payments: PaidCashflowLedger
    source_digest: str
    mark_mpor_mode: str = "ActualDate"

    def __post_init__(self) -> None:
        if not isinstance(self.netting_set, str) or not self.netting_set.strip():
            raise ValueError("source netting set is required")
        if self.assignments.trade_ids != self.marks.trade_ids:
            raise ValueError("source netting assignment order differs from raw marks")
        if self.payments.netting_set != self.netting_set:
            raise ValueError("source paid ledger netting set differs")
        if self.payments.identity != self.marks.identity:
            raise ValueError("source marks and paid ledger identities differ")
        if (len(self.source_digest) != 64
                or any(ch not in "0123456789abcdef" for ch in self.source_digest)):
            raise ValueError("source closeout digest must be SHA-256")
        if self.mark_mpor_mode not in {"ActualDate", "StickyDate"}:
            raise ValueError("source marks must declare ActualDate or StickyDate MPOR valuation")


def _source_digest(*parts: object) -> str:
    digest = sha256()
    digest.update(repr(parts).encode("utf-8"))
    return digest.hexdigest()


def _path_output_digest(dates, identity, named_arrays: Mapping[str, np.ndarray]) -> str:
    digest = sha256(repr((tuple(dates), identity)).encode("utf-8"))
    for name, array in sorted(named_arrays.items()):
        values = np.ascontiguousarray(array, dtype=np.float64)
        digest.update(name.encode("utf-8"))
        digest.update(repr(values.shape).encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def _ccs_flow_digest(values: ExposureCCSPathValues) -> str:
    metadata = []
    arrays: dict[str, np.ndarray] = {}
    for row in sorted(values.ledger,
                       key=lambda item: (item.trade_id, item.flow_id, item.payment_date)):
        key = json.dumps((row.trade_id, row.flow_id), separators=(",", ":"))
        metadata.append((row.trade_id, row.flow_id, row.kind,
                         row.payment_date.isoformat(), row.currency))
        arrays[f"{key}:local"] = row.local_amount
        arrays[f"{key}:paid-base"] = row.paid_amount_domestic
    return _path_output_digest(tuple(metadata), values.identity, arrays)


def _mark_cube(trade_ids, dates, mark_paths, identity) -> TradeMarkCube:
    ids = tuple(trade_ids)
    npath = len(identity.path_ids)
    cube = []
    for trade_id in ids:
        array = np.asarray(mark_paths[trade_id], dtype=float)
        if array.shape != (len(dates), npath) or not np.isfinite(array).all():
            raise ValueError(f"{trade_id} raw source marks must have finite [date,path] axes")
        cube.append(array.T)
    return TradeMarkCube(ids, tuple(dates), np.stack(cube), identity.base_currency,
                         identity.day_counter, identity.path_ids, identity)


def _ledger(netting_set: str, marks: TradeMarkCube, rows, source_digest: str
            ) -> PaidCashflowLedger:
    ordered = tuple(sorted(rows, key=lambda row: (row[0], row[1])))
    ids = tuple(row[1] for row in ordered)
    if len(ids) != len(set(ids)):
        raise ValueError("source paid cashflow IDs must be unique")
    amounts = tuple(tuple(float(value) for value in row[2]) for row in ordered)
    return PaidCashflowLedger(
        ledger_id=f"{netting_set}/{source_digest[:20]}", netting_set=netting_set,
        payment_ids=ids, payment_dates=tuple(row[0] for row in ordered),
        amounts=amounts, currency=marks.currency, path_ids=marks.path_ids,
        identity=marks.identity)


def ccs_closeout_inputs(
    book: CCSContractBook,
    values: ExposureCCSPathValues,
    *, netting_set: str,
) -> ExposureProductCloseoutInputs:
    """Bind priced original CCS path marks and already converted paid flows."""
    if not isinstance(book, CCSContractBook) or not isinstance(values, ExposureCCSPathValues):
        raise TypeError("typed source CCS book and priced path values are required")
    contracts = tuple(book.contracts)
    trade_ids = tuple(contract.trade_id for contract in contracts)
    if (len(set(trade_ids)) != len(trade_ids)
            or set(trade_ids) != set(values.marks_eur)
            or set(values.marks_eur) != set(values.paid_eur)):
        raise ValueError("CCS source trade IDs must match priced mark and paid-flow rows")
    trade_id_set = set(trade_ids)
    if any(row.trade_id not in trade_id_set for row in values.ledger):
        raise ValueError("CCS paid flow references an unpriced source trade")
    source_hashes = dict(values.source_sha256)
    if (source_hashes.get("portfolioFile") != book.source_sha256
            or source_hashes.get("conventionsFile") != book.fx_convention_sha256):
        raise ValueError("CCS marks are not bound to the selected source contract book")
    if (values.identity.measure != DOMESTIC_BANK_ACCOUNT
            or values.identity.base_currency != values.identity.measure_currency
            or values.identity.clock_reference_date != values.dates[0]):
        raise ValueError("CCS marks require a same-currency domestic scenario identity")
    date_index = {day: index for index, day in enumerate(values.dates)}
    ledger_totals = {trade_id: np.zeros_like(values.paid_eur[trade_id])
                     for trade_id in trade_ids}
    for row in values.ledger:
        if row.payment_date not in date_index:
            raise ValueError("CCS path grid omits a source paid cashflow date")
        if row.paid_amount_domestic.shape != (len(values.identity.path_ids),):
            raise ValueError("CCS paid flow path order differs from scenario identity")
        ledger_totals[row.trade_id][date_index[row.payment_date]] += row.paid_amount_domestic
    if any(not np.array_equal(ledger_totals[trade_id], values.paid_eur[trade_id])
           for trade_id in trade_ids):
        raise ValueError("CCS source paid paths differ from the dated cashflow ledger")
    marks = _mark_cube(trade_ids, values.dates, values.marks_eur, values.identity)
    assignments = NettingAssignments(trade_ids, tuple(contract.netting_set for contract in contracts))
    trade_to_netting = dict(zip(trade_ids, assignments.netting_sets))
    if netting_set not in trade_to_netting.values():
        raise ValueError(f"CCS source has no trades in netting set {netting_set!r}")
    rows = []
    for row in values.ledger:
        if trade_to_netting.get(row.trade_id) != netting_set:
            continue
        payment_id = json.dumps((row.trade_id, row.flow_id), separators=(",", ":"))
        rows.append((row.payment_date, payment_id, row.paid_amount_domestic))
    digest = _source_digest(book.source_sha256, book.fx_convention_sha256,
                            values.source_sha256, values.model_spec_fingerprint,
                            values.model_fingerprints, values.curve_fingerprints,
                            values.projection_curve_fingerprints,
                            _ccs_flow_digest(values),
                            _path_output_digest(values.dates, values.identity,
                                                {f"mark:{key}": value for key, value in values.marks_eur.items()} |
                                                {f"paid:{key}": value for key, value in values.paid_eur.items()}),
                            values.path_arrays_fingerprint)
    payments = _ledger(netting_set, marks, rows, digest)
    return ExposureProductCloseoutInputs(netting_set, marks, assignments, payments, digest)


def _fra_netting_sets(source: ExposureFraPricingDiagnostic) -> Mapping[str, str]:
    portfolio_path = source.market.source_files["portfolioFile"]
    if not portfolio_path.is_file():
        raise ValueError("original FRA portfolio file is missing")
    raw = portfolio_path.read_bytes()
    expected = source.market.source_sha256.get("portfolioFile")
    if not expected or sha256(raw).hexdigest() != expected:
        raise ValueError("original FRA portfolio differs from the selected source valuation")
    root = ET.fromstring(raw)
    if root.tag != "Portfolio":
        raise ValueError("original FRA portfolio root is unsupported")
    result: dict[str, str] = {}
    for trade in root.findall("./Trade"):
        trade_id = trade.get("id", "")
        values = trade.findall("./Envelope/NettingSetId")
        if (not trade_id or len(values) != 1 or not (values[0].text or "").strip()
                or trade_id in result):
            raise ValueError("FRA source needs one unique netting set per named trade")
        result[trade_id] = values[0].text.strip()
    if not result or set(result) != set(source.npv_base):
        raise ValueError("FRA source netting assignments differ from the priced trade set")
    return MappingProxyType(result)


def fra_closeout_inputs(
    source: ExposureFraPricingDiagnostic,
    values: ExposureFraPathValues,
    *, netting_set: str,
) -> ExposureProductCloseoutInputs:
    """Bind source FRA/OIS marks, netting IDs, and converted paid path flows."""
    if (not isinstance(source, ExposureFraPricingDiagnostic)
            or not isinstance(values, ExposureFraPathValues)):
        raise TypeError("typed source FRA diagnostic and priced path values are required")
    if source.simulation_market is None:
        raise ValueError("source-resampled FRA pricing market is required for closeout")
    if (values.source_valuation_digest != source.valuation_digest
            or values.simulation_xml_sha256 != source.simulation_market.source_sha256):
        raise ValueError("FRA path marks do not match the selected source valuation")
    netting_by_trade = _fra_netting_sets(source)
    trade_ids = tuple(source.npv_base)
    if set(trade_ids) != set(values.marks_eur) or set(trade_ids) != set(values.paid_eur):
        raise ValueError("FRA source trade IDs must match priced mark and paid-flow rows")
    if (values.identity.measure != DOMESTIC_BANK_ACCOUNT
            or values.identity.base_currency != values.identity.measure_currency
            or values.identity.clock_reference_date != values.dates[0]):
        raise ValueError("FRA marks require a same-currency domestic scenario identity")
    marks = _mark_cube(trade_ids, values.dates, values.marks_eur, values.identity)
    assignments = NettingAssignments(trade_ids, tuple(netting_by_trade[key] for key in trade_ids))
    if netting_set not in assignments.netting_sets:
        raise ValueError(f"FRA source has no trades in netting set {netting_set!r}")
    date_index = {day: index for index, day in enumerate(values.dates)}
    payment_dates: dict[str, set[date]] = {}
    for row in source.cashflows:
        if row.payment_date > values.identity.clock_reference_date:
            payment_dates.setdefault(row.trade_id, set()).add(row.payment_date)
    rows = []
    for trade_id in trade_ids:
        if netting_by_trade[trade_id] != netting_set:
            continue
        if trade_id not in payment_dates:
            continue
        paid = np.asarray(values.paid_eur[trade_id], dtype=float)
        if paid.shape != (len(values.dates), len(values.identity.path_ids)):
            raise ValueError(f"FRA paid amounts for {trade_id} have invalid axes")
        for payment_date in sorted(payment_dates[trade_id]):
            if payment_date not in date_index:
                raise ValueError(f"FRA path grid omits payment date {payment_date}")
            payment_id = json.dumps((trade_id, payment_date.isoformat()),
                                    separators=(",", ":"))
            rows.append((payment_date, payment_id, paid[date_index[payment_date]]))
    digest = _source_digest(tuple(sorted(source.market.source_sha256.items())),
                            source.valuation_digest, values.model_spec_fingerprint,
                            values.model_fingerprints, values.curve_fingerprints,
                            values.simulation_xml_sha256,
                            _path_output_digest(values.dates, values.identity,
                                                {f"mark:{key}": value for key, value in values.marks_eur.items()} |
                                                {f"paid:{key}": value for key, value in values.paid_eur.items()}))
    payments = _ledger(netting_set, marks, rows, digest)
    return ExposureProductCloseoutInputs(netting_set, marks, assignments, payments, digest)


def domestic_bank_account_numeraire(paths: DomesticGaussianPaths) -> NumerairePaths:
    """Adapt the source path builder's account paths to the closeout contract."""
    if not isinstance(paths, DomesticGaussianPaths):
        raise TypeError("typed domestic Gaussian paths are required")
    if (paths.identity.measure != DOMESTIC_BANK_ACCOUNT
            or paths.identity.measure_currency != paths.identity.base_currency):
        raise ValueError("domestic bank-account measure and currency are required")
    account = np.exp(paths.log_domestic_account)
    if not np.isfinite(account).all():
        raise ValueError("domestic bank-account numeraires must be finite")
    return numeraire_paths_from_date_path(
        paths.grid.calendar_dates, account, clock_id=paths.grid.model_clock,
        identity=paths.identity)


def closeout_with_selected_csa(
    inputs: ExposureProductCloseoutInputs,
    margin_schedule: MarginEventSchedule,
    closeout_schedule: CloseoutSchedule,
    numeraire_paths: NumerairePaths,
    csa_terms: CsaTerms,
    *, initial_vm: float = 0.0,
    cashflow_mode: MporCashFlowMode | str | None = None,
    mpor_mode: str = "ActualDate",
) -> CollateralizedCloseoutPaths:
    """Feed raw source values through the generic active-CSA closeout kernels.

    The caller must resolve an active CSA and its currency/remuneration terms
    before calling. When the mode is omitted, this ORE-bound adapter resolves
    the source default: ``BothPay`` for ``ActualDate`` and ``NonePay`` for
    ``StickyDate``. Explicit ActualDate modes use ORE's signed
    ``NonePay``/``WePay``/``TheyPay``/``BothPay`` policy and supplied measure
    numeraires. For ``StickyDate``, only ``NonePay`` is valid and the closeout
    mark already carries the intervening flows, so its separate gap is zero.
    """
    if not isinstance(inputs, ExposureProductCloseoutInputs):
        raise TypeError("source exposure closeout inputs are required")
    if not isinstance(numeraire_paths, NumerairePaths):
        raise TypeError("typed NumerairePaths are required")
    if not isinstance(csa_terms, CsaTerms):
        raise TypeError("resolved active CsaTerms are required")
    if mpor_mode not in {"ActualDate", "StickyDate"}:
        raise ValueError("MPOR mode must be ActualDate or StickyDate")
    if cashflow_mode is None:
        # Keep the source's mode default at this ORE-bound adapter boundary.
        # ActualDate defaults to BothPay; StickyDate can only use NonePay.
        cashflow_mode = (MporCashFlowMode.BOTH_PAY if mpor_mode == "ActualDate"
                         else MporCashFlowMode.NONE_PAY)
    try:
        resolved_cashflow_mode = MporCashFlowMode(cashflow_mode)
    except (TypeError, ValueError) as exc:
        raise ValueError("unsupported MPOR cashflow mode") from exc
    marks = inputs.marks
    identity = marks.identity
    if (numeraire_paths.identity != identity or numeraire_paths.dates != marks.dates
            or numeraire_paths.path_ids != marks.path_ids):
        raise ValueError("source marks and numeraire must share identity, dates, and path order")
    if (identity.measure_currency != identity.base_currency
            or csa_terms.currency != identity.measure_currency):
        raise ValueError("selected CSA currency must equal the raw source mark/measure currency")
    if inputs.mark_mpor_mode != mpor_mode:
        raise ValueError("closeout gap mode must match the valuation mode bound to source marks")
    date_index = {day: index for index, day in enumerate(numeraire_paths.dates)}
    required_dates = closeout_schedule.default_dates + closeout_schedule.closeout_dates
    if (mpor_mode == "ActualDate"
            and resolved_cashflow_mode != MporCashFlowMode.BOTH_PAY):
        required_dates += inputs.payments.payment_dates
    if any(day not in date_index for day in required_dates):
        raise ValueError("numeraire grid omits a default, payment, or closeout date")
    factors = []
    for default, closeout in zip(closeout_schedule.default_dates,
                                 closeout_schedule.closeout_dates):
        event = []
        close_index = date_index[closeout]
        for payment in inputs.payments.payment_dates:
            if (mpor_mode == "StickyDate"
                    or resolved_cashflow_mode == MporCashFlowMode.BOTH_PAY):
                event.append((1.0,) * len(numeraire_paths.path_ids))
                continue
            payment_index = date_index[payment]
            event.append(tuple(
                numeraire_paths.values[path][close_index]
                / numeraire_paths.values[path][payment_index]
                if default < payment <= closeout else 1.0
                for path in range(len(numeraire_paths.path_ids))))
        factors.append(tuple(event))
    accumulation = GapCashflowAccumulationFactors(
        ledger_id=inputs.payments.ledger_id,
        policy_id="measure-numeraire-payment-to-closeout-v1",
        payment_ids=inputs.payments.payment_ids,
        default_dates=closeout_schedule.default_dates,
        closeout_dates=closeout_schedule.closeout_dates,
        factors=tuple(factors), currency=inputs.payments.currency,
        path_ids=inputs.payments.path_ids, identity=identity)
    gaps: GapCashflowPaths = accumulate_gap_cashflows(
        inputs.payments, closeout_schedule, accumulation,
        cashflow_mode=resolved_cashflow_mode, mpor_mode=mpor_mode)
    return collateralized_closeout_from_raw_marks(
        inputs.marks, inputs.assignments, inputs.netting_set, margin_schedule,
        closeout_schedule, gaps, csa_terms, expected_identity=identity,
        initial_vm=initial_vm)
