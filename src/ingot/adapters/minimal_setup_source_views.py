"""Build canonical working views from resolved MinimalSetup file references."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.minimal_setup_request import MinimalSetupRequest


def resolved_minimal_setup_source_views(request: MinimalSetupRequest):
    """Stage resolved files and equivalent libor/default selector views."""
    temporary = tempfile.TemporaryDirectory(prefix="ingot-minimal-setup-source-")
    root = Path(temporary.name)
    native = root / "native"
    companion = root / "companion"
    native.mkdir()
    for name, path in request.files.items():
        (native / name).write_bytes(path.read_bytes())

    source_root = ET.fromstring(request.ore_file.read_bytes())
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
    for node in source_root.findall("./Markets/Parameter"):
        node.text = "libor"
    analytic_references = {
        "simulationConfigFile": "simulation.xml",
        "pricingEnginesFile": "simulation_pricingengine.xml",
        "csaFile": "netting.xml",
    }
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
