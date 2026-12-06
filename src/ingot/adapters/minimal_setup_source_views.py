"""Build canonical working views from resolved MinimalSetup file references."""
from __future__ import annotations

import shutil
import tempfile
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.minimal_setup_request import MinimalSetupRequest
from ingot.adapters.ore_market_selection import resolve_market_roles


def _market_signature(root: ET.Element, todays_market: Path):
    roles = resolve_market_roles(root, todays_market)
    return tuple(sorted((name, tuple(sorted(
        (section, tuple(sorted(mapping.values.items())))
        for section, mapping in role.objects.items())))
        for name, role in roles.items()))


def resolved_minimal_setup_source_views(request: MinimalSetupRequest):
    """Stage resolved files and equivalent libor/default selector views."""
    temporary = tempfile.TemporaryDirectory(prefix="ingot-minimal-setup-source-")
    root = Path(temporary.name)
    native = root / "native"
    companion = root / "companion"
    native.mkdir()
    for name, path in request.files.items():
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != request.source_sha256.get(name):
            temporary.cleanup()
            raise ValueError(f"MinimalSetup source changed after request resolution: {name}")
        (native / name).write_bytes(payload)

    ore_payload = request.ore_file.read_bytes()
    if sha256(ore_payload).hexdigest() != request.source_sha256.get("ore.xml"):
        temporary.cleanup()
        raise ValueError("MinimalSetup ore.xml changed after request resolution")

    source_root = ET.fromstring(ore_payload)
    setup_references = {
        "curveConfigFile": "curveconfig.xml",
        "conventionsFile": "conventions.xml",
        "marketConfigFile": "todaysmarket.xml",
        "marketDataFile": "market_20160205_flat.txt",
        "fixingDataFile": "fixings_20160205.txt",
        "portfolioFile": "portfolio_swap.xml",
        "pricingEnginesFile": "pricingengine.xml",
        "inputPath": ".",
        "outputPath": "../Output",
    }
    for name, value in setup_references.items():
        node = source_root.find(f"./Setup/Parameter[@name='{name}']")
        if node is not None:
            node.text = value
    for selector in ("libor", "default"):
        view_root = ET.fromstring(ET.tostring(source_root, encoding="utf-8"))
        for node in view_root.findall("./Markets/Parameter"):
            node.text = selector
        if _market_signature(view_root, request.files["todaysmarket.xml"]
                             ) != request.resolved_market_signature:
            temporary.cleanup()
            raise ValueError(
                f"MinimalSetup {selector!r} source view differs from resolved market objects")
    for node in source_root.findall("./Markets/Parameter"):
        node.text = "libor"
    analytic_references = {}
    if "simulation.xml" in request.files:
        analytic_references["simulationConfigFile"] = "simulation.xml"
    if "simulation_pricingengine.xml" in request.files:
        analytic_references["pricingEnginesFile"] = "simulation_pricingengine.xml"
    if "netting.xml" in request.files:
        analytic_references["csaFile"] = "netting.xml"
    for analytic in source_root.findall("./Analytics/Analytic"):
        for parameter in analytic.findall("./Parameter"):
            value = analytic_references.get(parameter.get("name", ""))
            if value is not None:
                parameter.text = value

    native_xml = ET.tostring(source_root, encoding="utf-8", xml_declaration=True)
    (native / "ore.xml").write_bytes(native_xml)
    companion.mkdir()
    for path in native.iterdir():
        if path.is_file():
            shutil.copyfile(path, companion / path.name)
    companion_root = ET.fromstring(native_xml)
    for node in companion_root.findall("./Markets/Parameter"):
        node.text = "default"
    (companion / "ore.xml").write_bytes(
        ET.tostring(companion_root, encoding="utf-8", xml_declaration=True))
    return temporary, native, companion


__all__ = ["resolved_minimal_setup_source_views"]
