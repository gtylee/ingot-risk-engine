"""Explicit binary64 ORE cubes, checked on separately repriced raw input."""
from __future__ import annotations

import gzip
import json
import os
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.validation.fast.ore_simulation_artifacts import read_ore_npv_cube
from .cases import _execute, _matching_cells, _named, _raw_hashes, _stage, _treasury, original_sources
from .test_linear_fva_one_sided_public_xml import BORROW, LEND, _case, _net_rows

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="independent native ORE CLI comparison is opt-in")


def _set_double(path):
    tree = ET.parse(path)
    xva = tree.find("./Analytics/Analytic[@type='xva']")
    ET.SubElement(xva, "Parameter", name="useDoublePrecisionCubes").text = "Y"
    tree.write(path)


def _tiny_linear_book(source, dst):
    swap, _, _, fx, _ = _treasury(source)
    case = _stage(source, dst, "capfloor", (swap, _named(fx, "Treasury-FX", "CPTY_A")),
                  analytics=("npv", "cashflow", "simulation", "xva"), seed=487)
    simulation = case / "Input/simulation.xml"
    tree = ET.parse(simulation)
    tree.find("./Parameters/Samples").text = "8"
    tree.write(simulation)
    _set_double(case / "Input/ore.xml")
    return case


def _read_cube(source, scratch):
    data = source.read_bytes()
    if not data.startswith(b"\x1f\x8b"):
        # The pinned ORE Mac binary can write plain text despite the suffix.
        scratch.write_bytes(gzip.compress(data, mtime=0))
        source = scratch
    return read_ore_npv_cube(source)


@pytest.mark.parametrize("explicit_simulation_base", [True, False])
def test_named_double_precision_runs_independent_native_linear_cli(
    original_sources, tmp_path, explicit_simulation_base,
):
    candidate = _tiny_linear_book(original_sources, tmp_path / "ingot")
    if not explicit_simulation_base:
        entry = candidate / "Input/ore.xml"
        tree = ET.parse(entry)
        simulation = tree.find("./Analytics/Analytic[@type='simulation']")
        simulation.remove(simulation.find("Parameter[@name='baseCurrency']"))
        tree.write(entry)
    shutil.copytree(tmp_path / "ingot", tmp_path / "native")
    native = tmp_path / "native/Examples/Case"
    raw = _raw_hashes(candidate)
    assert _raw_hashes(native) == raw
    a, b = _execute(candidate), _execute(native, native=True)
    assert a.returncode == b.returncode == 0, a.stdout+a.stderr+b.stdout+b.stderr
    actual, expected = tuple(_read_cube(root/"Output/cube.csv.gz", tmp_path/f"cube-{i}.gz")
                             for i, root in enumerate((candidate, native)))
    assert actual.uses_double_precision and expected.uses_double_precision
    assert (actual.asof, actual.dates, actual.ids, actual.samples, actual.depth) == (
        expected.asof, expected.dates, expected.ids, expected.samples, expected.depth)
    assert actual.samples == 8 and actual.depth == 1
    assert np.count_nonzero(actual.values != actual.values.astype(np.float32)) > 0
    np.testing.assert_allclose(actual.t0_values, expected.t0_values, atol=1e-6, rtol=0.)
    np.testing.assert_allclose(actual.values, expected.values, atol=2e-5, rtol=0.)
    keys = ("#Id", "DateIndex", "Sample", "Depth")
    for name in ("rawcube.csv", "netcube.csv"):
        _matching_cells(candidate, native, name, keys, {"Value": 1.01e-4})
    for name in ("xva.csv", "exposure_trade_Treasury-EUR.csv", "exposure_trade_Treasury-FX.csv",
                 "exposure_nettingset_CPTY_A.csv"):
        assert (candidate/"Output"/name).read_bytes() == (native/"Output"/name).read_bytes()
    manifest = json.loads((candidate/"Output/ingot_original_report_manifest.json").read_text())
    assert manifest["core_analytics_complete"]
    for item in manifest["artifacts"]:
        if item["name"] in {"scenario_cube", "raw_npv_cube", "netting_cube", "static_credit_and_exposure"}:
            assert item["status"] == "COMPLETE"
    scope = next(item for item in manifest["artifacts"] if item["name"] == "simulation_scope")
    assert scope["cube_storage_precision"] == "float64"
    assert _raw_hashes(candidate) == _raw_hashes(native) == raw


def test_double_precision_does_not_enable_active_csa(original_sources, tmp_path):
    candidate = _tiny_linear_book(original_sources, tmp_path / "ingot")
    path = candidate / "Input/netting.xml"
    tree = ET.parse(path)
    tree.find(".//NettingSet[NettingSetId='CPTY_A']/ActiveCSAFlag").text = "true"
    tree.write(path)
    output = _execute(candidate)
    assert output.returncode == 255
    assert "useDoublePrecisionCubes" in output.stdout+output.stderr
    assert "inactive CSA" in output.stdout+output.stderr
    assert not (candidate/"Output/cube.csv.gz").exists()


@pytest.mark.parametrize(("side", "fva"), [
    ("borrow", True), ("borrow", False), ("lend", True), ("lend", False), ("both", True),
])
def test_double_precision_preserves_named_funding_semantics(original_sources, tmp_path, side, fva):
    candidate = _case(original_sources, tmp_path/"ingot", side=side, fva=fva)
    _set_double(candidate/"Input/ore.xml")
    raw = _raw_hashes(candidate)
    shutil.copytree(tmp_path/"ingot", tmp_path/"native")
    native = tmp_path/"native/Examples/Case"
    a, b = _execute(candidate), _execute(native, native=True)
    assert a.returncode == b.returncode == 0, a.stdout+a.stderr+b.stdout+b.stderr
    expected, actual = _net_rows(native), _net_rows(candidate)
    assert len(expected) == len(actual) == 2
    assert (native/"Output/xva.csv").read_bytes() == (candidate/"Output/xva.csv").read_bytes()
    for label, fields in (("borrow", BORROW), ("lend", LEND)):
        nonzero = any(float(row[field]) != 0 for row in actual for field in fields)
        assert nonzero == (side in {label, "both"})
        if not nonzero:
            assert all(row[field] == "0.00" for row in actual for field in fields)
    manifest = json.loads((candidate/"Output/ingot_original_report_manifest.json").read_text())
    scope = next(item for item in manifest["artifacts"] if item["name"] == "simulation_scope")
    assert scope["cube_storage_precision"] == "float64"
    assert _raw_hashes(candidate) == _raw_hashes(native) == raw


@pytest.mark.parametrize("selector,name,value,diagnostic", [
    ("./Analytics/Analytic[@type='simulation']", "baseCurrency", "USD", "simulation baseCurrency"),
    ("./Setup", "baseCurrency", "USD", "native pricing baseCurrency"),
    ("./Analytics/Analytic[@type='simulation']", "storeExerciseValues", "Y", "storeExerciseValues"),
    ("./Analytics/Analytic[@type='simulation']", "storeSensis", "Y", "storeSensis"),
    ("./Analytics/Analytic[@type='simulation']", "cubeNpvOverlay", "Y", "cubeNpvOverlay"),
])
def test_unrepresented_double_cube_scope_cannot_publish_cube_or_xva(
    original_sources, tmp_path, selector, name, value, diagnostic,
):
    candidate = _tiny_linear_book(original_sources, tmp_path / "ingot")
    entry = candidate / "Input/ore.xml"
    tree = ET.parse(entry)
    node = tree.find(selector)
    control = node.find(f"Parameter[@name='{name}']")
    if control is None:
        control = ET.SubElement(node, "Parameter", name=name)
    control.text = value
    tree.write(entry)
    raw = _raw_hashes(candidate)
    output = _execute(candidate)
    assert output.returncode == 255
    message = output.stdout + output.stderr
    assert "useDoublePrecisionCubes" in message and diagnostic in message
    bundle = candidate / "Output"
    manifest = json.loads((bundle / "ingot_original_report_manifest.json").read_text())
    assert not manifest["core_analytics_complete"] and not manifest["computed_report_files"]
    assert all(not (bundle / name).exists() for name in (
        "cube.csv.gz", "rawcube.csv", "netcube.csv", "xva.csv",
    ))
    assert _raw_hashes(candidate) == raw
