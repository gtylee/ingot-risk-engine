"""Source-bound CSA and unilateral exercise-credit data."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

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
    root = ET.fromstring(csa_raw)
    if root.tag != "NettingSetDefinitions":
        raise ValueError("invalid exercise CSA source root")
    seen, inactive = set(), set()
    for node in root.findall("NettingSet"):
        ids, flags = node.findall("NettingSetId"), node.findall("ActiveCSAFlag")
        if len(ids) != 1 or len(flags) != 1:
            raise ValueError("exercise CSA requires unique netting identity and active flag")
        name, flag = (ids[0].text or "").strip(), (flags[0].text or "").strip().lower()
        if not name or name in seen or flag not in {"true", "false"}:
            raise ValueError("duplicate or malformed exercise CSA netting definition")
        seen.add(name)
        if flag == "false":
            inactive.add(name)
    return ExerciseCsaSource(path, sha256(csa_raw).hexdigest(), frozenset(inactive), frozenset(seen - inactive))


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
        source[name] = raw.decode("utf-8")
    credits = {}
    for netting in netting_sets:
        cp = counterparties[netting]
        curve = _source_hazard_curve(
            curve_config_text=source["curveConfigFile"],
            conventions_text=source["conventionsFile"],
            market_text=source["marketDataFile"], asof=assembly.asof,
            curve_reference=default_curves.values[cp],
            role_configuration=role.selected_configuration,
            role_source_id=default_curves.source_ids[cp],
        )
        credits[netting] = (curve, tuple(curve.survival(day) for day in dates))
    csa.assert_unchanged()
    return credits
