"""Fresh pinned ORE comparison of legal agreement calendars and MPOR modes."""
from __future__ import annotations

import os
import shutil
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ingot.adapters.report_inputs.exposure_linear_lgm_xva import build_original_exposure_linear_lgm_xva
from ingot.adapters.report_inputs.exposure_ccs_xva import build_original_exposure_ccs_xva

from .active_mixed_stress_cases import stage_active_mixed
from .cases import original_sources, _execute, _raw_hashes, _rows, _set
from .gross_offset_cases import NETS

pytestmark = pytest.mark.skipif(os.environ.get("INGOT_NATIVE_ORACLE") != "1",
                                reason="fresh pinned native ORE comparison is opt-in")


@pytest.mark.parametrize("variant,mode,period,call,post,ia", [
    ("linear16", "Symmetric", "0W", "1D", "1D", 0),
    ("linear16", "AsymmetricCVA", "2W", "1D", "1D", 0),
    ("linear16", "AsymmetricDVA", "2W", "1D", "1D", 0),
    ("linear16", "Symmetric", "1W", "2D", "3D", 1500),
    ("swaps16", "AsymmetricCVA", "1W", "2D", "3D", 1500),
])
def test_native_active_mpor_mode(original_sources, tmp_path, variant, mode, period, call, post, ia):
    case, _ = stage_active_mixed(original_sources, tmp_path/"ingot",
                                     variant=variant, samples=4)
    entry = case/"Input/ore.xml"
    tree = ET.parse(entry)
    _set(tree.getroot(), "Analytics/Analytic[@type='xva']/Parameter[@name='calculationType']", mode)
    tree.write(entry)
    netting = case/"Input/netting.xml"
    tree = ET.parse(netting)
    for i, (_, net, _, _) in enumerate(NETS[:4]):
        details = tree.find(f"NettingSet[NettingSetId='{net}']/CSADetails")
        _set(details, "MarginPeriodOfRisk", period)
        _set(details, "MarginingFrequency/CallFrequency", call)
        _set(details, "MarginingFrequency/PostFrequency", post)
        _set(details, "IndependentAmount/IndependentAmountHeld", ia if i % 2 == 0 else -ia)
    tree.write(netting)
    shutil.copytree(tmp_path/"ingot", tmp_path/"native")
    native = tmp_path/"native/Examples/Case"
    hashes = _raw_hashes(case)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout+expected.stderr
    candidate = _execute(case)
    assert hashes == _raw_hashes(case) == _raw_hashes(native)
    assert candidate.returncode == 255, candidate.stdout+candidate.stderr
    diagnostic = _rows(case, "xva_diagnostic.csv", ("#TradeId", "NettingSetId"))
    reference = _rows(native, "xva.csv", ("#TradeId", "NettingSetId"))
    maximum = 0.
    for _, net, _, _ in NETS:
        key=("",net)
        assert diagnostic[key]["CVA"] == reference[key]["CVA"], (net, diagnostic[key], reference[key])
        actual = _rows(case, f"exposure_nettingset_{net}_diagnostic.csv", ("Date",))
        expected = _rows(native, f"exposure_nettingset_{net}.csv", ("Date",))
        assert actual.keys() == expected.keys()
        for day, got in actual.items():
            for field in ("EPE", "ENE", "PFE", "ExpectedCollateral"):
                error = abs(float(got[field]) - float(expected[day][field]))
                maximum = max(maximum, error)
                assert error <= .010001, (mode, net, day, field, error)
    print(f"{mode}/{period}/{call}/{post}: 410 profile dates, maximum {maximum:g}; native net CVA exact cents")

    # The diagnostic CLI intentionally does not emit a native-named net cube.
    # Inspect the exact source API value rather than infer it from mean exposure.
    build = (build_original_exposure_ccs_xva if variant == "swaps16"
             else build_original_exposure_linear_lgm_xva)
    stored = build(entry).active_exposure_by_netting_set
    native_cube = _rows(native, "netcube.csv", ("#Id", "DateIndex", "Sample", "Depth"))
    count = 0
    path_error = 0.
    for (net, day, path, depth), row in native_cube.items():
        if net not in stored or int(day) == 0:
            continue
        assert depth == "0"
        result = stored[net]
        assert result.calculation_type == mode
        assert str(result.default_dates[int(day)-1]) == row["Date"]
        got = float(np.float32(result.stored_exposure[int(day)-1][int(path)-1]))
        want = float(row["Value"])
        error = abs(got - want)
        # Same native stored-float precision plus CSV print quantization as
        # the existing raw-cube tests; never loosen the monetary report gate.
        assert error <= abs(float(np.spacing(np.float32(want)))) + .000101, (net, day, path, error)
        path_error = max(path_error, error)
        count += 1
    assert count == 4*81*4
    print(f"{count} native net-cube pathwise values max stored-float difference {path_error:g}")
