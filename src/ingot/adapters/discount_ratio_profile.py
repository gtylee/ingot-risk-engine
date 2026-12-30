"""Semantic probe for the raw DiscountRatio curve capability."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.report_inputs.curvebuilding_source_contracts import _selected_columns


def _configured_source(entrypoint: Path, setup: dict[str, str], key: str, *,
                       paths: OreRunPaths | None = None) -> tuple[Path, bytes]:
    value = setup.get(key, "")
    if not value:
        raise ValueError(f"Setup/{key} is missing")
    ref = Path(value)
    input_root = entrypoint.parent.resolve() if paths is None else paths.input_dir
    candidate = ref if ref.is_absolute() else input_root / ref
    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError(f"Setup/{key} does not resolve to a regular source file")
    resolved = candidate.resolve()
    shared_root = entrypoint.parent.parent.parent / "Input"
    if not (resolved.is_relative_to(input_root) or resolved.is_relative_to(shared_root.resolve())):
        raise ValueError(f"Setup/{key} escapes configured ORE input roots")
    return resolved, resolved.read_bytes()


def discount_ratio_profile_matches(ore_xml: Path, *, paths: OreRunPaths | None = None) -> bool:
    """Identify a curves request whose referenced ORE recipe contains a ratio.

    The probe uses active analytics and the configured curve definition. It
    deliberately ignores entrypoint names, source hashes and fixture labels.
    The full source builder validates all selected roles and inputs afterward.
    """
    try:
        entrypoint = Path(ore_xml)
        if entrypoint.is_symlink() or not entrypoint.is_file():
            return False
        # Keep raw source lookup rooted at the real case tree for relative
        # ordinary invocations, after rejecting an entrypoint symlink.
        entrypoint = entrypoint.resolve(strict=True)
        root = ET.parse(entrypoint).getroot()
        if root.tag != "ORE":
            return False
        analytics_blocks = root.findall("./Analytics")
        setup_blocks = root.findall("./Setup")
        if len(analytics_blocks) != 1 or len(setup_blocks) != 1:
            return False

        active: set[str] = set()
        seen: set[str] = set()
        for analytic in analytics_blocks[0].findall("./Analytic"):
            kind = (analytic.get("type") or "").strip()
            if not kind or kind in seen:
                return False
            seen.add(kind)
            params: dict[str, str] = {}
            for parameter in analytic.findall("./Parameter"):
                name = (parameter.get("name") or "").strip()
                if not name or name in params or list(parameter):
                    return False
                params[name] = (parameter.text or "").strip()
            flag = params.get("active", "N").upper()
            if flag not in {"Y", "N"}:
                return False
            if flag == "Y":
                active.add(kind)
        if not {"npv", "cashflow", "curves"}.issubset(active):
            return False

        setup: dict[str, str] = {}
        for parameter in setup_blocks[0].findall("./Parameter"):
            name = (parameter.get("name") or "").strip()
            if not name or name in setup or list(parameter):
                return False
            setup[name] = (parameter.text or "").strip()
        _, curve_bytes = _configured_source(entrypoint, setup, "curveConfigFile", paths=paths)
        market_path, market_bytes = _configured_source(entrypoint, setup, "marketConfigFile", paths=paths)
        curve_config = ET.fromstring(curve_bytes)
        if curve_config.tag != "CurveConfiguration":
            return False
        curves_parameters = analytics_blocks[0].findall(
            "./Analytic[@type='curves']/Parameter[@name='configuration']")
        if len(curves_parameters) > 1:
            return False
        curves_configuration = (
            (curves_parameters[0].text or "").strip() if curves_parameters else "default"
        )
        if not curves_configuration:
            return False
        _, selected = _selected_columns(
            market_path, market_bytes, curves_configuration)
        definitions = {}
        for node in curve_config.findall("./YieldCurves/YieldCurve"):
            curve_id = (node.findtext("./CurveId") or "").strip()
            if curve_id:
                definitions[curve_id] = node
        for _, _, reference in selected:
            parts = reference.split("/")
            if len(parts) != 3 or parts[0] != "Yield":
                continue
            definition = definitions.get(parts[2])
            if definition is None:
                continue
            currency = (definition.findtext("./Currency") or "").strip().upper()
            if (currency == parts[1].strip().upper()
                    and definition.find("./Segments/DiscountRatio") is not None):
                return True
        return False
    except (OSError, ET.ParseError, TypeError, ValueError):
        return False


def discount_ratio_analytics_error(ore_xml: Path) -> str | None:
    """Reject active report parameters this route cannot render."""
    try:
        root = ET.parse(Path(ore_xml)).getroot()
    except (OSError, ET.ParseError, TypeError, ValueError) as exc:
        return f"DiscountRatio entrypoint is unreadable: {exc}"
    supported = {
        "npv": {"active", "baseCurrency", "outputFileName"},
        "cashflow": {"active", "outputFileName"},
        "curves": {
            "active", "configuration", "grid", "calendar", "outputFileName",
            "outputTodaysMarketCalibration", "todaysMarketCalibrationPrecision",
        },
    }
    for analytic in root.findall("./Analytics/Analytic"):
        kind = (analytic.get("type") or "").strip()
        parameters = {
            (node.get("name") or "").strip()
            for node in analytic.findall("./Parameter")
        }
        active = next((node for node in analytic.findall(
            "./Parameter[@name='active']")), None)
        if active is None or (active.text or "").strip().upper() != "Y":
            continue
        allowed = supported.get(kind)
        if allowed is None:
            return f"active analytic {kind!r} is outside the DiscountRatio report contract"
        extra = parameters - allowed
        if extra:
            return f"active {kind} analytic parameters are unsupported: {sorted(extra)}"
    return None


__all__ = ["discount_ratio_profile_matches", "discount_ratio_analytics_error"]
