"""Resolve the original CCS XVA and selected credit source contracts."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from math import isclose
from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.adapters.report_inputs.curvebuilding_credit import build_credit_series
from ingot.adapters.report_inputs.curvebuilding_credit_common import read_credit_quotes
from ingot.adapters.product_inputs.ore_ccs import compile_exposure_ccs
from ingot.errors import UnsupportedInputError
from ingot.exposure.closeout import DefaultProbabilityIncrements


def _one(root: ET.Element, path: str, label: str) -> ET.Element:
    nodes = root.findall(path)
    if len(nodes) != 1:
        raise UnsupportedInputError(f"CCS XVA requires exactly one {label}")
    return nodes[0]


def source_netting_contract(assembly):
    """Resolve the selected one-netting-set, inactive zero-MPOR source route."""
    try:
        root = ET.fromstring(assembly.entrypoint.read_bytes())
        analytic = _one(root, "./Analytics/Analytic[@type='xva']", "xva analytic")
        params = {node.attrib.get("name"): (node.text or "").strip()
                  for node in analytic.findall("./Parameter")}
        if len(params) != len(analytic.findall("./Parameter")):
            raise UnsupportedInputError("CCS XVA analytic has duplicate parameters")
        if params.get("active") != "Y" or params.get("baseCurrency") != "EUR":
            raise UnsupportedInputError("CCS XVA requires active EUR reporting")
        if params.get("cva") != "Y" or params.get("exposureProfiles") != "Y":
            raise UnsupportedInputError("CCS XVA requires the configured CVA and exposure profile outputs")
        if params.get("exposureProfilesByTrade") != "Y":
            raise UnsupportedInputError("CCS XVA requires the configured trade-level exposure profiles")
        if any(params.get(key, "N") == "Y" for key in ("dva", "fva", "colva", "mva", "kva")):
            raise UnsupportedInputError("additional CCS XVA adjustments are outside this zero-MPOR route")
        filename = params.get("csaFile")
        if not filename or Path(filename).name != filename:
            raise UnsupportedInputError("CCS xva csaFile must be a local input filename")
        candidate = assembly.entrypoint.parent / filename
        if candidate.is_symlink() or not candidate.is_file():
            raise UnsupportedInputError("CCS netting source must be a regular file beside its entrypoint")
        path = candidate.resolve()
        if path.parent != assembly.entrypoint.parent:
            raise UnsupportedInputError("CCS netting source must resolve beside its entrypoint")
        netting_root = ET.fromstring(path.read_bytes())
        book = compile_exposure_ccs(
            assembly.source_files["portfolioFile"].read_bytes(),
            assembly.source_files["conventionsFile"].read_bytes(),
        )
        portfolio_root = ET.fromstring(assembly.source_files["portfolioFile"].read_bytes())
        trade_bindings = {}
        for trade in portfolio_root.findall("./Trade"):
            trade_id = trade.attrib.get("id", "")
            cp = (trade.findtext("./Envelope/CounterParty") or "").strip()
            net = (trade.findtext("./Envelope/NettingSetId") or "").strip()
            if not trade_id or not cp or not net or trade_id in trade_bindings:
                raise UnsupportedInputError("CCS trade requires unique id, counterparty and netting set")
            trade_bindings[trade_id] = (cp, net)
        if set(trade_bindings) != {item.trade_id for item in book.contracts}:
            raise UnsupportedInputError("CCS netting bindings differ from the source contract book")
        used = set(trade_bindings.values())
        netting_sets = {}
        for node in netting_root.findall("./NettingSet"):
            net_id = (node.findtext("./NettingSetId") or "").strip()
            if not net_id or net_id in netting_sets:
                raise UnsupportedInputError("CCS netting set IDs must be unique")
            netting_sets[net_id] = node
        if len(used) != 1:
            raise UnsupportedInputError("CCS XVA route requires one source netting set and counterparty")
        counterparty, netting_set = next(iter(used))
        definition = netting_sets.get(netting_set)
        if definition is None:
            raise UnsupportedInputError("CCS portfolio netting set is not defined by source CSA file")
        details = _one(definition, "./CSADetails", "CCS CSA details")
        active_csa = (_one(definition, "./ActiveCSAFlag", "CCS CSA active flag").text or "").strip()
        csa_currency = (_one(details, "./CSACurrency", "CCS CSA currency").text or "").strip()
        mpor = (_one(details, "./MarginPeriodOfRisk", "CCS CSA margin period of risk").text or "").strip()
        if (active_csa.casefold() != "false" or csa_currency.upper() != "EUR" or mpor != "0W"):
            raise UnsupportedInputError("CCS XVA route supports only inactive EUR CSA with zero MPOR")
        return path, params, book, counterparty, netting_set, sha256(path.read_bytes()).hexdigest()
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedInputError(f"cannot resolve original CCS XVA source: {exc}") from exc


def build_selected_ccs_credit(assembly, names: tuple[str, ...], dates: tuple[date, ...]):
    """Sample selected raw hazard/default curves on the exact scenario dates."""
    role = assembly.roles["pricing"].selector
    mappings = role.objects.get("DefaultCurves")
    if mappings is None:
        raise UnsupportedInputError("selected pricing role has no default-curve mappings")
    selected = tuple(("credit", name, mappings.values.get(name, "")) for name in names)
    if any(not reference for _kind, _name, reference in selected):
        raise UnsupportedInputError("selected pricing role is missing a requested default curve")
    grid = tuple((day.isoformat(), day) for day in dates)
    curve_config = assembly.source_files["curveConfigFile"].read_bytes()
    conventions = assembly.source_files["conventionsFile"].read_bytes()
    market_data = assembly.source_files["marketDataFile"].read_bytes()
    survival, blockers, residuals = build_credit_series(
        selected, curve_config=curve_config, conventions=conventions,
        market_data=market_data, pricing_role=role,
        yields=assembly.available_curves, asof=assembly.asof, grid=grid,
    )
    if blockers or set(survival) != {item[2] for item in selected}:
        raise UnsupportedInputError(f"selected CCS default curves are unsupported: {blockers}")

    config = ET.fromstring(curve_config)
    recovery_by_ref = {}
    for _kind, _name, reference in selected:
        parts = reference.split("/")
        if len(parts) != 3 or parts[0] != "Default":
            raise UnsupportedInputError("selected CCS default curve reference is malformed")
        nodes = [node for node in config.findall("./DefaultCurves/DefaultCurve")
                 if (node.findtext("./CurveId") or "").strip() == parts[2]]
        if (len(nodes) != 1 or (nodes[0].findtext("./Currency") or "").strip().upper() != parts[1]):
            raise UnsupportedInputError("selected CCS default curve differs from raw configuration")
        recovery_key = (nodes[0].findtext("./RecoveryRate") or "").strip()
        if not recovery_key:
            raise UnsupportedInputError("selected CCS default curve has no recovery quote")
        value = read_credit_quotes(market_data, {recovery_key}, assembly.asof)[recovery_key]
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


__all__ = ["source_netting_contract", "build_selected_ccs_credit", "default_increments"]
