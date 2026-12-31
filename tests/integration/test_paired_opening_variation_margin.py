"""Opening cash VM on two of the three legal nets in a mixed CCS/IRS book."""
from xml.etree import ElementTree as ET

import pytest

from ingot.engine import run

from tests.integration.test_paired_mpor_extended_frozen_native import (
    _RECORD, _TRANSPORT, _enter_replay, _read, _run, _stage,
)

_CASE = _RECORD["cases"]["multi_wepay_active"]
_OPENING = {"CPTY_A": -300_000, "CPTY_C": 90_000}


def _stage_opening(tmp_path):
    case = _stage(tmp_path, _CASE)
    entry = case / "Input" / _CASE["entrypoint"]
    tree = ET.parse(entry)
    xva = tree.find("./Analytics/Analytic[@type='xva']")
    ET.SubElement(xva, "Parameter", name="collateralBalancesFile").text = "opening.xml"
    tree.write(entry)
    root = ET.Element("CollateralBalances")
    for net, amount in _OPENING.items():
        balance = ET.SubElement(root, "CollateralBalance")
        for name, value in (("NettingSetId", net), ("Currency", "EUR"),
                            ("InitialMargin", "0"), ("VariationMargin", str(amount))):
            ET.SubElement(balance, name).text = value
    ET.ElementTree(root).write(case / "Input/opening.xml")
    return case


def test_opening_vm_through_regular_and_saved_cli(tmp_path, monkeypatch):
    case = _stage_opening(tmp_path)
    _run(case, _CASE)
    output = case / "Output"
    # Pinned ORE standalone witness at bf423b2, using these same raw inputs.
    native_asof = {"CPTY_A": ("0.00", "663981.94", "-963981.95"),
                   "CPTY_C": ("257985.13", "0.00", "347985.13")}
    for net, amount in _OPENING.items():
        _, (row, *_) = _read(output / f"exposure_nettingset_{net}.csv")
        assert tuple(row[key] for key in ("EPE", "ENE", "ExpectedCollateral")) == native_asof[net]
        npv = float(row["ExpectedCollateral"])
        assert float(row["EPE"]) == pytest.approx(max(npv - amount, 0.), abs=.02)
        assert float(row["ENE"]) == pytest.approx(max(amount - npv, 0.), abs=.02)
    _, pv = _read(output / "npv.csv")
    assert {row["#TradeId"]: row["NPV(Base)"] for row in pv} == {
        "Funding-EUR-Hedge": "-258860.972940", "Funding-NonReset": "-705065.304568",
        "Funding-Reset": "347867.978827",
    }
    _, xva = _read(output / "xva.csv")
    assert next(r for r in xva if r["#TradeId"] == "" and r["NettingSetId"] == "CPTY_A")["CVA"] == "2501.97"
    replayed = {
        p.name: p.read_bytes() for p in output.iterdir()
        if p.name in (*_TRANSPORT, "xva.csv", "netcube.csv", "rawcube.csv")
        or p.name.startswith(("exposure_", "colva_"))
    }
    assert len(replayed) == 12
    entry = case / "Input" / _CASE["entrypoint"]
    original = entry.read_bytes()
    _enter_replay(case, _CASE)
    assert "published supported raw reports" in _run(case, _CASE, expected=255)
    assert {name: (output / name).read_bytes() for name in replayed} == replayed

    # The in-process API requires a request without effective calendar
    # overrides. The saved cube grid still has to match the selected source.
    replay_source = entry.read_bytes()
    tree = ET.parse(entry)
    setup = tree.find("Setup")
    setup.remove(setup.find("Parameter[@name='calendarAdjustment']"))
    tree.write(entry)
    with monkeypatch.context() as context:
        context.chdir(case)
        run(entry.relative_to(case))
    assert {name: (output / name).read_bytes() for name in replayed} == replayed
    entry.write_bytes(replay_source)

    previous = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    opening = case / "Input/opening.xml"
    opening.write_bytes(opening.read_bytes().replace(b"<InitialMargin>0", b"<InitialMargin>1", 1))
    for replay in (True, False):
        if not replay:
            entry.write_bytes(original)
        assert "single isolated opening balance with zero VM" in _run(case, _CASE, expected=255)
        assert {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()} == previous
