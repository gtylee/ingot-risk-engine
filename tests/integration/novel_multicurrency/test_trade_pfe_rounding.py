"""Pinned native trade PFE formatting on a fresh book of local swaps."""
from collections import defaultdict
import csv
from decimal import Decimal
from math import floor, modf
import os
import shutil
from xml.etree import ElementTree as ET

import pytest

from .cases import _execute, _raw_hashes, _set, _stage, _treasury, original_sources

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh native ORE comparison is opt-in")


def _trade_pfe_and_raw_ranks(case, samples, quantile):
    output = case / "Output"
    marks = defaultdict(list)
    with (output / "rawcube.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["Depth"] == "0" and row["DateIndex"] != "0":
                marks[row["#Id"], row["Date"]].append(float(row["Value"]))
    assert marks and all(len(values) == samples for values in marks.values())
    rank = floor(quantile * (samples - 1) + 0.5)
    selected = {key: max(0., sorted(values)[rank]) for key, values in marks.items()}
    pfe = {}
    for path in sorted(output.glob("exposure_trade_*.csv")):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                key = row["#TradeId"], row["Date"]
                assert key not in pfe
                pfe[key] = row["PFE"]
    assert selected.keys() <= pfe.keys()
    return pfe, selected


def test_native_trade_pfe_rounds_shared_positive_half_and_no_tie_marks(original_sources, tmp_path):
    book = _treasury(original_sources)[:3]
    for trade, multiplier in zip(book, (32, 16, 8), strict=True):
        trade.set("id", "PFE-HOLDOUT-" + trade.get("id"))
        for amount in trade.findall("./SwapData/LegData/Notionals/Notional"):
            amount.text = format(Decimal(amount.text) * multiplier, "f")
    candidate = _stage(original_sources, tmp_path / "ingot", "fra", book,
                       analytics=("npv", "cashflow", "simulation", "xva"), seed=491)
    samples, quantile = 32, .95
    sim = candidate / "Input/simulation.xml"
    tree = ET.parse(sim)
    _set(tree, "Parameters/Samples", samples)
    tree.write(sim)
    shutil.copytree(tmp_path / "ingot", tmp_path / "native")
    native = tmp_path / "native/Examples/Case"
    hashes = _raw_hashes(native)
    assert hashes == _raw_hashes(candidate)
    a, b = _execute(native, native=True), _execute(candidate)
    assert a.returncode == b.returncode == 0, a.stdout + a.stderr + b.stdout + b.stderr
    assert hashes == _raw_hashes(native) == _raw_hashes(candidate)

    expected, expected_marks = _trade_pfe_and_raw_ranks(native, samples, quantile)
    actual, actual_marks = _trade_pfe_and_raw_ranks(candidate, samples, quantile)
    assert expected == actual
    assert len(actual) == len(book) * 82
    assert actual_marks.keys() == expected_marks.keys()
    covered = set()
    for key, value in expected_marks.items():
        if value <= 0 or actual_marks[key] != value:
            continue
        fractional, whole = modf(value)
        if fractional == .5 and int(whole) % 2 == 0:
            assert expected[key] == str(int(whole) + 1)
            assert format(value, ".0f") != expected[key]
            covered.add("half")
        elif .375 <= fractional < .5:
            assert expected[key] == str(int(whole))
            covered.add("below")
        elif .5 < fractional <= .625:
            assert expected[key] == str(int(whole) + 1)
            covered.add("above")
    assert covered == {"half", "below", "above"}
