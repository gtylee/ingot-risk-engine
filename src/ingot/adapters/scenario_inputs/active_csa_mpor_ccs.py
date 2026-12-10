"""Collateralize mixed rates/FX trade cubes using ORE Symmetric MPOR rules.

The module is intentionally downstream of instrument valuation.  It accepts
the common per-trade, base-currency, float-stored scenario cube produced by
the CCS/IRS path builder, then applies one explicitly selected active CSA per
netting set.  No trade-type special casing is needed in the collateral ledger.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
import json
import xml.etree.ElementTree as ET

from ingot.collateral.ore_request_types import NettingSetTerms
from ingot.collateral.ore_request_errors import UnsupportedOreCollateralRequest
from ingot.collateral.remuneration import PathwiseFixingLedger, CollateralFxPaths
from ingot.adapters.scenario_inputs.ore_mpor_symmetric import (
    OreSymmetricDefaultExposure, ore_symmetric_default_exposure,
)
from ingot.adapters.ore_collateral_request_xml import _parse_netting_sets
from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.report_inputs.exposure_ccs_xva_source import (
    build_selected_ccs_credit, reject_unsupported_ccs_margin_credit,
)
from ingot.adapters.scenario_inputs.ore_mpor_remuneration import _next_fixing, _pydate
from ingot.conventions.indices import make_overnight_index
from ingot.conventions.daycounts import day_counter
from ingot.errors import UnsupportedInputError
from ingot.exposure.kernels import (
    CreditInputs, DiscountedMarkCube, NettingAssignments, XvaResult, compute_cva_dva,
)
from ingot.reports.exposure import rows_from_deflated_profile, render_netting_exposure
from ingot.reports.xva import XVA_FIELDS, XvaRow, render_xva
import QuantLib as ql
import numpy as np


@dataclass(frozen=True, slots=True)
class ActiveCsaMporNettingResult:
    """One netting set's source-style collateralized profile and credit result."""

    netting_set_id: str
    exposure: OreSymmetricDefaultExposure
    credit: CreditInputs
    adjustments: XvaResult

    def __post_init__(self) -> None:
        if (not self.netting_set_id
                or self.exposure.netting_set != self.netting_set_id
                or self.credit.dates != self.exposure.profiles.dates
                or self.credit.clock_id != self.exposure.profiles.clock_id
                or not isinstance(self.adjustments, XvaResult)):
            raise ValueError("active-CSA MPOR result must share one netting, date and scenario identity")


@dataclass(frozen=True, slots=True)
class ActiveCsaMporSourceRun:
    """Source-bound collateralized valuation for one active mixed-product net."""

    result: ActiveCsaMporNettingResult
    assignments: NettingAssignments
    counterparty: str
    own_obligor: str | None
    maturity: date
    source_sha256: tuple[tuple[str, str], ...]
    csa_sha256: str
    credit_provenance: str

    def __post_init__(self) -> None:
        if (self.result.netting_set_id not in self.assignments.netting_sets
                or not self.counterparty
                or self.counterparty == self.own_obligor
                or self.maturity < self.result.exposure.profiles.dates[0]
                or len(self.csa_sha256) != 64 or not self.credit_provenance
                or not self.source_sha256):
            raise ValueError("source active-CSA result must retain its selected legal and input lineage")


def build_active_csa_mpor_netting_result(
    cube: DiscountedMarkCube,
    assignments: NettingAssignments,
    terms: NettingSetTerms,
    remuneration: PathwiseFixingLedger,
    credit: CreditInputs,
    *,
    maturity,
    quantile: float,
    calculation_type: str = "Symmetric",
) -> ActiveCsaMporNettingResult:
    """Apply source Symmetric default-cube/lagged-VM semantics to one net.

    ``cube`` must be the native-compatible float32-stored, already
    numeraire-deflated per-trade cube.  ``ore_symmetric_default_exposure``
    nets all assigned trades before applying the selected CSA and uses the
    configured pathwise remuneration ledger.  This supports a heterogeneous
    set of local IRS and cross-currency swaps because their marks share the
    source reporting currency and path identity.
    """
    if not isinstance(cube, DiscountedMarkCube):
        raise TypeError("native-compatible deflated per-trade cube is required")
    if not isinstance(assignments, NettingAssignments) or cube.trade_ids != assignments.trade_ids:
        raise UnsupportedInputError("active CSA requires exact source trade assignment/order agreement")
    if not isinstance(terms, NettingSetTerms) or not terms.active or not terms.bilateral:
        raise UnsupportedInputError("active bilateral CSA terms are required")
    if terms.netting_set_id not in assignments.netting_sets:
        raise UnsupportedInputError("active CSA netting set has no assigned trade marks")
    if not isinstance(remuneration, PathwiseFixingLedger):
        raise TypeError("source pathwise collateral remuneration ledger is required")
    if (remuneration.identity != cube.identity
            or remuneration.update_dates != cube.dates
            or remuneration.currency != terms.currency
            or remuneration.index_name != terms.remuneration_index.strip().upper()):
        raise UnsupportedInputError("CSA remuneration index, dates, currency or path identity differ from cube")
    if credit.dates != cube.dates or credit.clock_id != cube.clock_id:
        raise UnsupportedInputError("active CSA credit inputs must match the exact cube dates and clock")

    exposure = ore_symmetric_default_exposure(
        cube, assignments, terms, remuneration,
        maturity=maturity, quantile=quantile, calculation_type=calculation_type,
    )
    # The stored symmetric exposure is already deflated at each default date.
    # Use the common credit kernel without applying another numeraire factor.
    adjustments = compute_cva_dva(exposure.profiles, credit)
    return ActiveCsaMporNettingResult(terms.netting_set_id, exposure, credit, adjustments)


def active_collateral_adjustments(exposure, terms, remuneration, numeraires):
    """Compute ORE's pathwise active-CSA COLVA and collateral-floor totals."""
    balances = np.asarray(exposure.settled_collateral, dtype=float).T
    rates = np.asarray(remuneration.rates, dtype=float)[1:].T
    nums = np.asarray(numeraires, dtype=float)
    dates = exposure.profiles.dates
    if (balances.shape != rates.shape or nums.shape != (len(exposure.identity.path_ids), len(dates))
            or balances.shape[1] != len(dates) - 1):
        raise UnsupportedInputError("active collateral adjustment axes differ from the source paths")
    dc = day_counter(remuneration.index_day_counter)
    colva = floor = 0.0
    for j, (previous, current) in enumerate(zip(dates, dates[1:])):
        accrual = dc.yearFraction(ql.Date.from_date(previous), ql.Date.from_date(current))
        balance = balances[:, j]
        rate = rates[:, j]
        spread = np.where(balance >= 0.0, terms.remuneration_spread_receive,
                          terms.remuneration_spread_pay)
        numeraire = nums[:, j + 1]
        colva += float(np.mean(-balance * spread * accrual / numeraire))
        floor += float(np.mean(-balance * np.maximum(-(rate - spread), 0.0)
                               * accrual / numeraire))
    return {"COLVA": colva, "CollateralFloor": floor}


def _ore_params(ore_xml: Path) -> tuple[ET.Element, dict[str, str]]:
    if ore_xml.is_symlink() or not ore_xml.is_file():
        raise UnsupportedInputError("active CSA source ORE file must be regular and non-symlink")
    try:
        root = ET.parse(ore_xml).getroot()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedInputError("active CSA ORE source is unreadable XML") from exc
    if root.tag != "ORE":
        raise UnsupportedInputError("active CSA source root must be ORE")
    nodes = root.findall("./Analytics/Analytic[@type='xva']/Parameter")
    params = {node.get("name"): (node.text or "").strip() for node in nodes}
    if len(params) != len(nodes) or params.get("active") != "Y":
        raise UnsupportedInputError("one active ORE XVA analytic with unique parameters is required")
    reject_unsupported_ccs_margin_credit(root, params)
    if params.get("writeIndividualExposureReports", "Y").strip().casefold() not in {"y", "yes", "true", "1"}:
        raise UnsupportedInputError("active CSA route requires writeIndividualExposureReports enabled")
    if params.get("firstMporCollateralAdjustment", "N").strip().casefold() not in {"n", "no", "false", "0"}:
        raise UnsupportedInputError("active CSA firstMporCollateralAdjustment is unsupported")
    if params.get("calculationType") not in {"Symmetric", "AsymmetricCVA", "AsymmetricDVA"} or params.get("cva") != "Y":
        raise UnsupportedInputError("active CSA route requires requested CVA and calculationType=Symmetric, AsymmetricCVA or AsymmetricDVA")
    if (params.get("MporMode", "ActualDate") != "ActualDate" or params.get("MporCashFlowMode", "BothPay") != "BothPay"
            or params.get("mporCashFlowMode", "BothPay") != "BothPay"):
        raise UnsupportedInputError("active CSA route supports ORE ActualDate/BothPay conventions only")
    if any(params.get(flag, "N") != "N" for flag in ("fva", "colva", "mva", "kva", "cvaSensi", "dim", "dynamicCredit", "exerciseNextBreak", "flipViewXVA",
        "fullInitialCollateralisation", "exposureProfilesUseCloseOutValues",
        "useDoublePrecisionCubes", "collateralFloor")):
        raise UnsupportedInputError("active CSA bridge currently computes CVA only")
    if params.get("collateralBalancesFile"):
        raise UnsupportedInputError("configured opening collateral balances are not supported by this bridge")
    if (params.get("dva", "N") != "Y" and params.get("dvaName")
            or any(params.get(name) for name in ("fvaBorrowingCurve", "fvaLendingCurve"))):
        raise UnsupportedInputError("named DVA/FVA inputs require their explicit active adjustment flags")
    if not params.get("csaFile"):
        raise UnsupportedInputError("active XVA analytic must select a CSA file")
    return root, params


def _selected_terms(ore_xml: Path, params: dict[str, str], netting_set_id: str) -> tuple[NettingSetTerms, str]:
    selected_path = ore_xml.parent / params["csaFile"]
    if selected_path.is_symlink() or not selected_path.is_file():
        raise UnsupportedInputError("active CSA file must be a regular file beside the selected ORE XML")
    csa_path = selected_path.resolve()
    if csa_path.parent != ore_xml.parent.resolve():
        raise UnsupportedInputError("active CSA file must be a regular file beside the selected ORE XML")
    try:
        raw = csa_path.read_bytes()
    except OSError as exc:
        raise UnsupportedInputError("selected active CSA XML is unreadable") from exc
    return active_terms_from_source(raw, netting_set_id), sha256(raw).hexdigest()


def active_terms_from_source(raw: bytes, netting_set_id: str) -> NettingSetTerms:
    """Resolve one active legal agreement from captured source bytes."""
    try:
        source = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise UnsupportedInputError("selected active CSA XML is unreadable") from exc
    if source.tag != "NettingSetDefinitions":
        raise UnsupportedInputError("active CSA XML requires NettingSetDefinitions")
    selected = [node for node in source.findall("./NettingSet")
                if (node.findtext("./NettingSetId") or "").strip() == netting_set_id]
    if len(selected) != 1:
        raise UnsupportedInputError("portfolio netting set must resolve to one selected source CSA")
    details = selected[0].find("./CSADetails")
    if details is None:
        raise UnsupportedInputError("selected active CSA requires CSADetails")
    for flag in ("ApplyInitialMargin", "CalculateIMAmount", "CalculateVMAmount"):
        nodes = details.findall(flag)
        if len(nodes) > 1 or (nodes and (nodes[0].text or "").strip().casefold() not in {"false", "0", "n", "no"}):
            raise UnsupportedInputError(f"selected active CSA {flag} is unsupported")
    wrapper = ET.Element("NettingSetDefinitions")
    wrapper.append(selected[0])
    try:
        terms, = _parse_netting_sets(wrapper)
    except UnsupportedOreCollateralRequest as exc:
        raise UnsupportedInputError(str(exc)) from exc
    return terms


def _source_remuneration_ledger(market, terms: NettingSetTerms, *, historical_fixings,
                                 asof: date, source_hashes: tuple[tuple[str, str], ...]) -> PathwiseFixingLedger:
    index_name = terms.remuneration_index.strip().upper()
    # Fixing identities are canonical, but the selected scenario market is
    # keyed by the exact configured index spelling (e.g. mixed-case names).
    # Resolve that binding once and reject ambiguous canonical duplicates.
    matches = tuple(name for name in market.projection_curves
                    if name.strip().upper() == index_name)
    if len(matches) != 1:
        raise UnsupportedInputError(f"selected CSA remuneration source is unavailable or ambiguous: {index_name}")
    source_index, = matches
    try:
        index = make_overnight_index(index_name)
        projection = market.projection_curves[source_index]
    except (KeyError, ValueError) as exc:
        raise UnsupportedInputError(f"selected CSA remuneration source is unavailable: {index_name}") from exc
    if index.currency().code().upper() != terms.currency or projection.currency != terms.currency:
        raise UnsupportedInputError("CSA remuneration index/curve currencies differ from collateral currency")
    observed = {(name.strip().upper(), day): rate for (name, day), rate in historical_fixings.items()}
    if any(day >= asof for _, day in observed):
        raise UnsupportedInputError("active CSA remuneration requires shared pre-asof fixing history")
    dates = tuple(market.paths.grid.calendar_dates)
    fixing_dates, value_dates, maturity_dates, accruals, rates = [], [], [], [], []
    for update_date in dates:
        fixing = _next_fixing(index, update_date)
        value_date = index.valueDate(fixing)
        maturity_date = index.maturityDate(value_date)
        accrual = float(index.dayCounter().yearFraction(value_date, maturity_date))
        fixing_day, value_day, maturity_day = map(_pydate, (fixing, value_date, maturity_date))
        if accrual <= 0 or maturity_date <= value_date:
            raise UnsupportedInputError("selected collateral index produced invalid fixing accrual dates")
        known = observed.get((index_name, fixing_day))
        if fixing_day < asof:
            if known is None:
                raise UnsupportedInputError(f"missing historical collateral fixing {index_name} {fixing_day}")
            path_rates = (float(known),) * len(market.paths.path_ids)
        else:
            path_rates = tuple(float(value) for value in market.forward_rate(
                source_index, update_date, value_day, maturity_day, accrual))
        fixing_dates.append(fixing_day)
        value_dates.append(value_day)
        maturity_dates.append(maturity_day)
        accruals.append(accrual)
        rates.append(path_rates)
    source_id = sha256(json.dumps({
        "index": index_name, "currency": terms.currency,
        "curve": projection.reference,
        "curve_fingerprint": market.paths.curve_fingerprints.get(projection.reference),
        "model": market.paths.model_spec_fingerprint,
        "source_hashes": source_hashes,
    }, sort_keys=True).encode()).hexdigest()
    fx = None
    if terms.currency != market.paths.identity.base_currency:
        base = market.paths.identity.base_currency
        fx = CollateralFxPaths(terms.currency, dates, tuple(tuple(float(x) for x in market.fx_spot(terms.currency, base, day)) for day in dates), market.paths.identity)
    return PathwiseFixingLedger(
        index_name, terms.currency, index.dayCounter().name(), projection.reference,
        dates, tuple(fixing_dates), tuple(value_dates), tuple(maturity_dates),
        tuple(accruals), tuple(rates), market.paths.path_ids,
        market.paths.identity, source_id, fx,
    )


def build_active_csa_mpor_source_run(
    ore_xml: Path, assembly, book, market_run, stored: DiscountedMarkCube,
    *, netting_set_id: str, own_obligor: str | None = None,
) -> ActiveCsaMporSourceRun:
    """Bind active CSA terms, index fixings and raw credit to one mixed trade cube."""
    ore_xml = Path(ore_xml).resolve()
    if assembly.entrypoint != ore_xml or stored.identity != market_run.generated_paths.scenarios.identity:
        raise UnsupportedInputError("active CSA source, selected market and path cube identities differ")
    _root, params = _ore_params(ore_xml)
    if params.get("dva", "N") == "Y":
        own_obligor = params.get("dvaName")
        if not own_obligor:
            raise UnsupportedInputError("requested DVA requires explicitly named own obligor")
    else:
        own_obligor = None
    terms, csa_digest = _selected_terms(ore_xml, params, netting_set_id)
    assignments = NettingAssignments(
        stored.trade_ids, tuple(book.bindings[trade][1] for trade in stored.trade_ids))
    counterparties = {book.bindings[trade][0] for trade, net in zip(
        stored.trade_ids, assignments.netting_sets, strict=True) if net == netting_set_id}
    if len(counterparties) != 1:
        raise UnsupportedInputError("one source credit obligor is required for each active CSA netting set")
    counterparty, = counterparties
    if counterparty == own_obligor:
        raise UnsupportedInputError("counterparty and own default obligors must be distinct")
    hashes = tuple(sorted(assembly.source_sha256.items()))
    remuneration = _source_remuneration_ledger(
        market_run.pricing_market, terms, historical_fixings=load_exposure_fixings(assembly),
        asof=assembly.asof, source_hashes=hashes,
    )
    credit_names = (counterparty, own_obligor) if params.get("dva", "N") == "Y" else (counterparty,)
    survival, recoveries, references, credit_digest = build_selected_ccs_credit(
        assembly, credit_names, stored.dates,
    )
    cp_ref = references[counterparty]
    own_ref = references.get(own_obligor)
    credit = CreditInputs(
        stored.dates, survival[cp_ref],
        survival[own_ref] if own_ref else (1.0,) * len(stored.dates),
        recoveries[cp_ref], recoveries[own_ref] if own_ref else 0.0,
        stored.clock_id, credit_digest,
    )
    maturity = max(book.maturities[trade] for trade, net in zip(
        stored.trade_ids, assignments.netting_sets, strict=True) if net == netting_set_id)
    result = build_active_csa_mpor_netting_result(
        stored, assignments, terms, remuneration, credit,
        maturity=maturity, quantile=float(params.get("quantile", "0.95")),
        calculation_type=params["calculationType"],
    )
    assembly.assert_sources_unchanged()
    return ActiveCsaMporSourceRun(
        result, assignments, counterparty, own_obligor, maturity,
        hashes, csa_digest, credit_digest,
    )


def render_active_csa_mpor_reports(source_run: ActiveCsaMporSourceRun, assembly) -> dict[str, str]:
    """Render the computed active-CSA net exposure and CVA report slice.

    Unimplemented XVA measures are emitted as ORE's explicit ``#N/A`` rather
    than fabricated zeroes. This slice deliberately does not claim trade-level
    marginal allocation or collateral-value adjustments.
    """
    if not isinstance(source_run, ActiveCsaMporSourceRun):
        raise TypeError("source-bound active CSA result is required")
    exposure = source_run.result.exposure
    profiles = exposure.profiles
    currency = profiles.currency
    try:
        role = assembly.roles["pricing"].selector
        discount_ref = role.objects["DiscountingCurves"].values[currency]
        discount_curve = assembly.available_curves[discount_ref]
    except (KeyError, AttributeError) as exc:
        raise UnsupportedInputError("active CSA report requires the selected reporting discount curve") from exc
    discounts = tuple(float(discount_curve.discount(ql.Date.from_date(day))) for day in profiles.dates)
    rows, basel = rows_from_deflated_profile(
        profiles, discount_factors=discounts, discount_reference=discount_ref,
        contract_maturity=source_run.maturity, key=source_run.result.netting_set_id,
        netting=True, expected_collateral=exposure.expected_collateral,
    )
    xva_values = {field: None for field in XVA_FIELDS}
    xva_values.update(
        CVA=source_run.result.adjustments.cva,
        DVA=source_run.result.adjustments.dva,
        BaselEPE=basel[0], BaselEEPE=basel[1],
    )
    xva_row = XvaRow(
        None, source_run.result.netting_set_id, currency, "None", xva_values,
    )
    return {
        "exposure_nettingset_{}.csv".format(source_run.result.netting_set_id):
            render_netting_exposure(profiles.dates[0], profiles.dates[-1], currency, rows),
        "xva.csv": render_xva(currency, (xva_row,)),
    }


__all__ = [
    "ActiveCsaMporNettingResult", "ActiveCsaMporSourceRun",
    "build_active_csa_mpor_netting_result", "build_active_csa_mpor_source_run",
    "render_active_csa_mpor_reports",
]
