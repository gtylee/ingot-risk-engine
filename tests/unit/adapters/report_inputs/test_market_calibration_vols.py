
from tests.fixtures.test_source_roots import NATIVE_ROOT, PYTHONORE_ROOT
from pathlib import Path
from dataclasses import replace

import pytest

from ingot.reports.market_calibration_vols import (
    VolatilityCalibrationObject, render_volatility_calibration_rows,
)
from ingot.adapters.report_inputs.minimal_setup_volatility import (
    build_minimal_setup_volatility_calibration_objects,
)


ENGINE = NATIVE_ROOT / 'Examples/MinimalSetup/Input'
GBP = PYTHONORE_ROOT / 'Examples/MinimalSetup/Input'


def test_raw_minimal_setup_volatility_rows_from_computed_source_targets():
    objects = build_minimal_setup_volatility_calibration_objects(ENGINE, GBP)
    assert [(obj.market_object_type, obj.market_object_id) for obj in objects] == [
        ("fxVol", "EURGBP"),
        ("irVol", "SwaptionVolatility/EUR/EUR_SWPTN"),
        ("irVol", "SwaptionVolatility/GBP/GBP_SWPTN"),
    ]
    assert [obj.source_quote_values for obj in objects] == [(0.129775,), (0.1,), (0.0015,)]
    assert [len(obj.source_hashes) for obj in objects] == [12, 6, 6]
    rows = render_volatility_calibration_rows(objects).splitlines()
    assert rows[0] == (
        "#MarketObjectType,MarketObjectId,ResultId,ResultKey1,ResultKey2,"
        "ResultKey3,ResultType,ResultValue")
    assert rows[1] == "fxVol,EURGBP,dayCounter,,,,string,na"
    assert rows[3] == "fxVol,EURGBP,atmType,,,,string,AtmDeltaNeutral"
    assert rows[10] == "fxVol,EURGBP,isArbitrageFree,,,,bool,true"
    assert rows[11] == (
        "irVol,SwaptionVolatility/EUR/EUR_SWPTN,dayCounter,,,,string,Actual/365 (Fixed)")
    assert rows[13] == (
        "irVol,SwaptionVolatility/EUR/EUR_SWPTN,isArbitrageFree,,,,bool,true")
    assert rows[14] == (
        "irVol,SwaptionVolatility/EUR/EUR_SWPTN,volatilityType,,,,string,ShiftedLognormal")
    assert rows[16] == (
        "irVol,SwaptionVolatility/GBP/GBP_SWPTN,calendar,,,,string,UK settlement")
    assert len(rows) == 19  # no grid rows: raw config has no Report section


def test_volatility_report_manifest_and_row_types_fail_closed():
    objects = build_minimal_setup_volatility_calibration_objects(ENGINE, GBP)
    with pytest.raises(ValueError, match="complete computed"):
        render_volatility_calibration_rows(objects[:-1])
    with pytest.raises(ValueError, match="native static row manifest"):
        replace(objects[0], fields=objects[0].fields[:-1])
    with pytest.raises(ValueError, match="boolean"):
        replace(objects[0], fields=objects[0].fields[:-1] +
                (("isArbitrageFree", "bool", "true"),))
