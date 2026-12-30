"""Resolve the original CCS XVA and selected credit source contracts."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isclose
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Mapping
import xml.etree.ElementTree as ET

from ingot.adapters.report_inputs.curvebuilding_credit import build_credit_series, bind_selected_credit_quotes
from ingot.adapters.report_inputs.exposure_linear_xva_controls import allocation_controls
from ingot.adapters.scenario_inputs.exposure_swap_portfolio import ExposureSwapPortfolio, compile_exposure_swap_portfolio
from ingot.adapters.scenario_inputs.exposure_paired_option_book import (
    ExposurePairedOptionBook, compile_paired_option_book,
)
from ingot.errors import UnsupportedInputError
from ingot.collateral.ore_request_types import NettingSetTerms, OpeningVariationMargin
from ingot.adapters.source_binding import BoundSourceFile
from ingot.adapters.ore_collateral_request_xml import _parse_netting_sets
from ingot.adapters.ore_netting_identity import ore_netting_definitions
from ingot.exposure.closeout import DefaultProbabilityIncrements
from ingot.reports.ore_request import (OreReportRequestError, parse_ore_boolean,
                                       xva_exposure_profile_flags)
from ingot.adapters.ore_csa_source import bind_ore_csa_source


def _one(root: ET.Element, path: str, label: str) -> ET.Element:
    nodes = root.findall(path)
    if len(nodes) != 1:
        raise UnsupportedInputError(f"CCS XVA requires exactly one {label}")
    return nodes[0]


@dataclass(frozen=True, slots=True)
class SourceCCSNettingContract:
    path: Path
    sha256: str
    params: Mapping[str, str]
    book: ExposureSwapPortfolio | ExposurePairedOptionBook
    counterparty_by_netting_set: Mapping[str, str]
    active_terms: Mapping[str, NettingSetTerms]
    opening_balances: Mapping[str, OpeningVariationMargin]
    opening_balance_source: BoundSourceFile | None

    def assert_sources_unchanged(self) -> None:
        if self.path.is_symlink() or sha256(self.path.read_bytes()).hexdigest() != self.sha256:
            raise UnsupportedInputError("CCS netting source changed during calculation")
        source = self.opening_balance_source
        if source is not None and (source.path.is_symlink() or source.path.read_bytes() != source.contents):
            raise UnsupportedInputError("CCS opening collateral source changed during calculation")

    def __post_init__(self):
        mappings = dict(self.counterparty_by_netting_set)
        if set(mappings.items()) != {(net, cp) for cp, net in self.book.bindings.values()}:
            raise UnsupportedInputError("CCS netting assignment must bind each set to one counterparty")
        object.__setattr__(self, "active_terms", MappingProxyType(dict(self.active_terms)))
        object.__setattr__(self, "opening_balances", MappingProxyType(dict(self.opening_balances)))
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        object.__setattr__(self, "counterparty_by_netting_set", MappingProxyType(mappings))


def _read_opening_balances(source: BoundSourceFile, active_terms: Mapping[str, NettingSetTerms],
                           currency: str) -> dict[str, OpeningVariationMargin]:
    root = ET.fromstring(source.contents)
    if root.tag != "CollateralBalances" or root.attrib or not len(root):
        raise UnsupportedInputError("opening collateral requires nonempty CollateralBalances XML")
    balances = {}
    for row in root:
        fields = {field.tag: (field.text or "").strip() for field in row}
        if (row.tag != "CollateralBalance" or row.attrib
                or len(row) != 4 or any(field.attrib or len(field) for field in row)
                or set(fields) != {"NettingSetId", "Currency", "InitialMargin", "VariationMargin"}):
            raise UnsupportedInputError("opening collateral requires one explicit VM and zero IM per row")
        net = fields["NettingSetId"]
        terms = active_terms.get(net)
        if (net in balances or terms is None or currency != terms.currency
                or currency != fields["Currency"]):
            raise UnsupportedInputError(
                "opening collateral must match a unique active netting set in the reporting and CSA currency")
        try:
            if float(fields["InitialMargin"]) != 0.:
                raise ValueError("nonzero IM")
            balances[net] = OpeningVariationMargin(net, currency, float(fields["VariationMargin"]))
        except ValueError as exc:
            raise UnsupportedInputError("opening collateral requires finite VM and zero IM") from exc
    return balances


def reject_unsupported_ccs_margin_credit(root: ET.Element, params: Mapping[str, str]) -> None:
    """Reject source controls whose native economic calculations are absent."""
    for flag in ("creditMigration", "generateCorrelations"):
        if params.get(flag, "N").strip().casefold() not in {"n", "no", "false", "0"}:
            raise UnsupportedInputError(f"CCS {flag} is unsupported")
    for field in ("deterministicInitialMarginFile", "creditMigrationConfig", "correlationInputFile"):
        if params.get(field):
            raise UnsupportedInputError(f"CCS {field} is unsupported")
    for analytic in root.findall("./Analytics/Analytic[@type='initialMargin']"):
        active = analytic.findall("./Parameter[@name='active']")
        if len(active) != 1 or (active[0].text or "").strip().casefold() not in {"n", "no", "false", "0"}:
            raise UnsupportedInputError("CCS active or ambiguous initialMargin analytic is unsupported")


def source_netting_contract(assembly, *, saved_cube_consumer: bool = False) -> SourceCCSNettingContract:
    """Resolve source netting sets, credit identities and scoped active CSA terms."""
    try:
        root = ET.fromstring(assembly.entrypoint.read_bytes())
        analytic = _one(root, "./Analytics/Analytic[@type='xva']", "xva analytic")
        params = {node.attrib.get("name"): (node.text or "").strip()
                  for node in analytic.findall("./Parameter")}
        if len(params) != len(analytic.findall("./Parameter")):
            raise UnsupportedInputError("CCS XVA analytic has duplicate parameters")
        reject_unsupported_ccs_margin_credit(root, params)
        base = (params.get("baseCurrency") if saved_cube_consumer
                else assembly.report_request.base_currency)
        if not base or params.get("active") != "Y" or params.get("baseCurrency") != base:
            raise UnsupportedInputError("CCS XVA requires active reporting in the configured NPV base")
        if not parse_ore_boolean(params.get("cva", "N"), "XVA/cva"):
            raise UnsupportedInputError("CCS XVA requires configured CVA")
        params["cva"] = "Y"
        xva_exposure_profile_flags(params)
        if params.get("writeIndividualExposureReports", "Y").strip().casefold() not in {"y", "yes", "true", "1"}:
            raise UnsupportedInputError("CCS route requires writeIndividualExposureReports enabled")
        if params.get("firstMporCollateralAdjustment", "N").strip().casefold() not in {"n", "no", "false", "0"}:
            raise UnsupportedInputError("CCS firstMporCollateralAdjustment is unsupported")
        if (params.get("dynamicCredit", "N") != "N"
                or params.get("exerciseNextBreak", "N") != "N"
                or params.get("dim", "N") != "N"
                or params.get("cvaSensi", "N") != "N"
                or any(params.get(key, "N") != "N" for key in (
                    "flipViewXVA", "fullInitialCollateralisation", "exposureProfilesUseCloseOutValues",
                    "useDoublePrecisionCubes", "mva", "kva"))):
            raise UnsupportedInputError("unsupported CCS XVA allocation, IM, dynamic credit or sensitivity controls")
        allocation_controls(params)
        if params.get("dva", "N") not in {"Y", "N"} or params.get("fva", "N") not in {"Y", "N"}:
            raise UnsupportedInputError("invalid CCS DVA/FVA source flag")
        if params.get("dva") == "Y" and not params.get("dvaName"):
            raise UnsupportedInputError("requested CCS DVA requires an explicitly named own-credit curve")
        borrow, lend = params.get("fvaBorrowingCurve", ""), params.get("fvaLendingCurve", "")
        if bool(borrow) != bool(lend) or (params.get("fva") == "Y" and not (borrow and lend)):
            raise UnsupportedInputError("CCS FVA requires both configured lending and borrowing curves")
        bound = bind_ore_csa_source(assembly.entrypoint, root, params.get("csaFile"),
                                    paths=getattr(assembly, "run_paths", None),
                                    label="CCS netting source")
        path, raw_netting = bound.path, bound.contents
        netting_root = ET.fromstring(raw_netting)
        book = (compile_paired_option_book(assembly)
                if saved_cube_consumer and params.get("calculationType") == "NoLag"
                and set(assembly.product_types) == {"CapFloor", "Swap"}
                else compile_exposure_swap_portfolio(assembly))
        counterparties = {}
        for cp, net in book.bindings.values():
            if counterparties.setdefault(net, cp) != cp:
                raise UnsupportedInputError("one source netting set cannot mix counterparties")
        netting_sets = ore_netting_definitions(netting_root)
        active_terms = {}
        for net, cp in counterparties.items():
            definition = netting_sets.get(net)
            if definition is None:
                raise UnsupportedInputError("CCS portfolio netting set is not defined by source CSA file")
            active_csa = (_one(definition, "./ActiveCSAFlag", "CCS CSA active flag").text or "").strip()
            # ORE consumes CSADetails only for active agreements. Inactive
            # definitions are unsecured regardless of any retained details.
            if parse_ore_boolean(active_csa, "ActiveCSAFlag"):
                details = _one(definition, "./CSADetails", "CCS CSA details")
                _one(details, "./CSACurrency", "CCS CSA currency")
                for flag in ("ApplyInitialMargin", "CalculateIMAmount", "CalculateVMAmount"):
                    nodes = details.findall(flag)
                    if len(nodes) > 1 or (nodes and (nodes[0].text or "").strip().casefold() not in {"false", "0", "n", "no"}):
                        raise UnsupportedInputError(f"active CCS CSA {flag} is unsupported")
                calculation_type = params.get("calculationType")
                if (calculation_type not in {"Symmetric", "AsymmetricCVA", "AsymmetricDVA"}
                        and not (saved_cube_consumer and calculation_type == "NoLag")):
                    raise UnsupportedInputError("unsupported active CCS CSA calculationType")
                wrapper = ET.Element("NettingSetDefinitions")
                normalized = ET.fromstring(ET.tostring(definition))
                normalized.find("./ActiveCSAFlag").text = "true"
                wrapper.append(normalized)
                terms, = _parse_netting_sets(wrapper)
                if terms.eligible_collateral_currencies != (terms.currency,):
                    raise UnsupportedInputError("active CCS CSA requires cash collateral in the CSA currency")
                if terms.independent_amount_type != "FIXED" or not terms.bilateral:
                    raise UnsupportedInputError("active CCS CSA requires bilateral fixed-amount collateral")
                active_terms[net] = terms
        if active_terms:
            sim = ET.parse(assembly.source_files["simulationFile"]).getroot()
            aggregation_indices = {(node.text or "").strip() for node in sim.findall(".//AggregationScenarioDataIndices/Index")}
            aggregation_currencies = {(node.text or "").strip() for node in sim.findall(".//AggregationScenarioDataCurrencies/Currency")}
            for terms in active_terms.values():
                if (terms.remuneration_index not in aggregation_indices
                        or (terms.currency != base and terms.currency not in aggregation_currencies)):
                    raise UnsupportedInputError("source aggregation is missing the selected CSA index or FX")
        if active_terms and (params.get("cvaSensi", "N") != "N"
                             or (params.get("MporMode", "ActualDate") != "ActualDate"
                                 and not (saved_cube_consumer and params.get("calculationType") == "NoLag"
                                          and params.get("MporMode") == "StickyDate"))
                             or params.get("MporCashFlowMode", "BothPay") != "BothPay"
                             or (not saved_cube_consumer
                                 and params.get("mporCashFlowMode", "BothPay") != "BothPay"
                                 and (assembly.report_request.active_by_name.get("simulation") is None
                                      or assembly.report_request.active_by_name["simulation"].parameter(
                                          "storeFlows", "N") != "Y"))):
            raise UnsupportedInputError("unsupported active CSA sensitivity or MPOR mode")
        if path.is_symlink() or not path.is_file() or path.read_bytes() != raw_netting:
            raise UnsupportedInputError("CCS netting source changed during resolution")
        balances, balance_source = {}, None
        if reference := params.get("collateralBalancesFile"):
            if not saved_cube_consumer or params.get("calculationType") != "NoLag" or not active_terms:
                raise UnsupportedInputError("opening collateral requires paired ActualDate NoLag with active CSA")
            balance_source = bind_ore_csa_source(
                assembly.entrypoint, root, reference, paths=getattr(assembly, "run_paths", None),
                label="opening collateral source")
            balances = _read_opening_balances(balance_source, active_terms, base)
        return SourceCCSNettingContract(
            path, bound.sha256, params, book, counterparties, active_terms, balances, balance_source)
    except (OSError, ET.ParseError, OreReportRequestError) as exc:
        raise UnsupportedInputError(f"cannot resolve original CCS XVA source: {exc}") from exc


def build_selected_ccs_credit(
    assembly, names: tuple[str, ...], dates: tuple[date, ...],
    *, market_role: Literal["pricing", "simulation"],
):
    """Sample explicitly selected credit without falling across analytic roles."""
    role = assembly.roles[market_role].selector
    mappings = role.objects.get("DefaultCurves")
    if mappings is None:
        raise UnsupportedInputError(f"selected {market_role} role has no default-curve mappings")
    selected = tuple(("credit", name, mappings.values.get(name, "")) for name in names)
    if any(not reference for _kind, _name, reference in selected):
        raise UnsupportedInputError(f"selected {market_role} role is missing a requested default curve")
    grid = tuple((day.isoformat(), day) for day in dates)
    source = {}
    for name in ("curveConfigFile", "conventionsFile", "marketDataFile"):
        raw = assembly.source_files[name].read_bytes()
        if sha256(raw).hexdigest() != assembly.source_sha256[name]:
            raise UnsupportedInputError(f"selected CCS credit source changed: {name}")
        source[name] = raw
    curve_config, conventions, market_data = (source[name] for name in
        ("curveConfigFile", "conventionsFile", "marketDataFile"))
    market_quotes = bind_selected_credit_quotes(selected, curve_config, market_data, assembly.asof)
    survival, blockers, residuals = build_credit_series(
        selected, curve_config=curve_config, conventions=conventions,
        market_data=market_data, pricing_role=role,
        yields=assembly.available_curves, asof=assembly.asof, grid=grid,
        market_quotes=market_quotes,
    )
    if blockers or set(survival) != {item[2] for item in selected}:
        raise UnsupportedInputError(f"selected CCS default curves are unsupported: {blockers}")

    config = ET.fromstring(curve_config)
    nodes_by_id = {(node.findtext("./CurveId") or "").strip(): node
                   for node in config.findall("./DefaultCurves/DefaultCurve")}
    recovery_by_ref = {}
    for reference in dict.fromkeys(item[2] for item in selected):
        parts = reference.split("/")
        if len(parts) != 3 or parts[0] != "Default":
            raise UnsupportedInputError("selected CCS default curve reference is malformed")
        node = nodes_by_id.get(parts[2])
        if (node is None or (node.findtext("./Currency") or "").strip().upper() != parts[1]):
            raise UnsupportedInputError("selected CCS default curve differs from raw configuration")
        recovery_key = (node.findtext("./RecoveryRate") or "").strip()
        if not recovery_key:
            raise UnsupportedInputError("selected CCS default curve has no recovery quote")
        value = market_quotes.read({recovery_key})[recovery_key]
        if not 0 <= value < 1:
            raise UnsupportedInputError("CCS default curve recovery must be in [0, 1)")
        recovery_by_ref[reference] = value
    source_hashes = tuple(sorted(assembly.source_sha256.items()))
    credit_digest = sha256(repr((source_hashes, tuple(sorted(survival.items())),
                                 tuple(sorted(recovery_by_ref.items())), residuals)).encode()).hexdigest()
    references = {name: reference for _kind, name, reference in selected}
    return survival, recovery_by_ref, references, credit_digest


def default_increments(dates: tuple[date, ...], survival: tuple[float, ...],
                       *, obligor: str, role: str, identity):
    if len(survival) != len(dates) or not isclose(survival[0], 1.0, rel_tol=0, abs_tol=1e-12):
        raise UnsupportedInputError("CCS default survival must start at one on the source as-of date")
    values = tuple(survival[i - 1] - survival[i] for i in range(1, len(dates)))
    return DefaultProbabilityIncrements(dates[1:], values, obligor, role, identity)


__all__ = ["SourceCCSNettingContract", "source_netting_contract", "build_selected_ccs_credit", "default_increments"]
