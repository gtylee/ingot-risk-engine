"""Source-bound CSA and unilateral exercise-credit data."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
from ingot.adapters.ore_netting_identity import ore_netting_definitions
from ingot.adapters.market_inputs.credit_quote_index import CreditQuoteIndex, selected_curve_quote_keys

from ingot.adapters.scenario_inputs.ore_mpor_credit import _source_hazard_curve


@dataclass(frozen=True, slots=True)
class ExerciseCsaSource:
    """One selected CSA snapshot throughout observation pricing and reporting."""
    path: Path
    sha256: str
    inactive_netting_sets: frozenset[str]

    active_netting_sets: frozenset[str] = frozenset()

    def assert_unchanged(self) -> None:
        if (self.path.is_symlink() or not self.path.is_file()
                or sha256(self.path.read_bytes()).hexdigest() != self.sha256):
            raise ValueError("selected exercise CSA source changed after resolution")


def bind_exercise_csa_source(assembly) -> ExerciseCsaSource:
    """Validate the requested unilateral analytic and bind CSA bytes once."""
    analytic = assembly.report_request.active_by_name.get("xva")
    if analytic is None or analytic.parameter("cva") != "Y":
        raise ValueError("source exercise path diagnostic requires active CVA")
    if analytic.parameter("dva", "N") != "N" or analytic.parameter("dvaName"):
        raise ValueError("exercise source slice supports only configured unilateral CVA")
    csa_file = analytic.parameter("csaFile")
    if not csa_file or Path(csa_file).name != csa_file or csa_file in {".", ".."}:
        raise ValueError("source exercise CVA requires an explicit local CSA file")
    path = assembly.entrypoint.parent / csa_file
    if path.is_symlink() or not path.is_file():
        raise ValueError("selected exercise CSA source must be a regular file")
    csa_raw = path.read_bytes()
    definitions = ore_netting_definitions(ET.fromstring(csa_raw))
    inactive = set()
    for name, node in definitions.items():
        flags = node.findall("ActiveCSAFlag")
        if len(flags) != 1:
            raise ValueError("exercise CSA requires unique active flag")
        flag = (flags[0].text or "").strip().lower()
        if flag not in {"true", "false"}:
            raise ValueError("malformed exercise CSA active flag")
        if flag == "false":
            inactive.add(name)
    return ExerciseCsaSource(path, sha256(csa_raw).hexdigest(), frozenset(inactive),
                             frozenset(definitions.keys() - inactive))


def resolve_exercise_credit(assembly, csa: ExerciseCsaSource, netting_sets,
                            counterparties, dates):
    """Resolve each selected credit curve from the same assembly source bytes."""
    csa.assert_unchanged()
    if not set(netting_sets) <= (csa.inactive_netting_sets | csa.active_netting_sets):
        raise ValueError("source exercise CVA slice requires explicit CSA definitions")
    # Exercise marks and their exposure paths are built from the simulation
    # market, so static XVA must bind counterparty credit to that same source
    # role.  Pricing-only credit changes are intentionally not an XVA input.
    role = assembly.roles["simulation"].selector
    default_curves = role.objects.get("DefaultCurves")
    if default_curves is None:
        raise ValueError("source simulation role lacks selected counterparty credit curves")
    source = {}
    for name in ("curveConfigFile", "conventionsFile", "marketDataFile"):
        raw = assembly.source_files[name].read_bytes()
        if sha256(raw).hexdigest() != assembly.source_sha256[name]:
            raise ValueError(f"selected exercise credit source changed: {name}")
        source[name] = raw
    curve_config = source["curveConfigFile"].decode("utf-8")
    conventions = source["conventionsFile"].decode("utf-8")
    # The role/source ID is part of published hazard provenance. Share only
    # exact bindings; aliases with a different source ID remain distinct.
    bindings = {net: (default_curves.values[counterparties[net]],
                      default_curves.source_ids[counterparties[net]]) for net in netting_sets}
    curve_ids = {reference.split("/")[-1] for reference, _ in bindings.values()}
    keys = selected_curve_quote_keys(ET.fromstring(curve_config).findall(
        "./DefaultCurves/DefaultCurve"), curve_ids)
    market_index = CreditQuoteIndex(source["marketDataFile"], keys, assembly.asof, strip_comments=True)
    market_text = market_index.text
    resolved = {}
    credits = {}
    for netting, binding in bindings.items():
        if binding not in resolved:
            reference, source_id = binding
            curve = _source_hazard_curve(
                curve_config_text=curve_config, conventions_text=conventions,
                market_text=market_text, asof=assembly.asof,
                curve_reference=reference, role_configuration=role.selected_configuration,
                role_source_id=source_id, market_index=market_index,
            )
            resolved[binding] = (curve, tuple(curve.survival(day) for day in dates))
        credits[netting] = resolved[binding]
    csa.assert_unchanged()
    return credits
