"""Pin native fixed precision without changing exposures or XVA inputs."""
import csv
from datetime import date
from io import StringIO
from math import inf, nextafter

import pytest

from ingot.reports.exposure import (
    ExposureRow, NET_FIELDS, TRADE_FIELDS, render_netting_exposure, render_trade_exposure,
)


_ASOF = date(2025, 1, 1)


def _report_row(renderer, values):
    report = renderer(_ASOF, _ASOF, "GBP", [ExposureRow("key", _ASOF, 0.0, "GBP", values)])
    return next(csv.DictReader(StringIO(report)))


def _neighbors(value):
    return nextafter(value, -inf), value, nextafter(value, inf)


def test_all_native_whole_unit_trade_fields_including_pfe_round_binary_neighbors():
    whole = tuple(field for field in TRADE_FIELDS if not field.startswith("TimeWeighted"))
    for value, token in zip(_neighbors(2.5), ("2", "3", "3"), strict=True):
        row = _report_row(render_trade_exposure, {field: value for field in TRADE_FIELDS})
        assert tuple(row[field] for field in whole) == (token,) * len(whole)
        assert row["Time"] == "0.000000"
    for value, token in zip(_neighbors(-2.5), ("-3", "-3", "-2"), strict=True):
        signed = {"AllocatedEPE": value, "AllocatedENE": value}
        row = _report_row(render_trade_exposure, dict.fromkeys(TRADE_FIELDS, 0.0) | signed)
        assert row["AllocatedEPE"] == row["AllocatedENE"] == token


@pytest.mark.parametrize(("level", "tokens"), [
    (0.125, ("0.12", "0.13", "0.13")),
    (0.625, ("0.62", "0.63", "0.63")),
    # Native scales by 100 in binary before rounding; the predecessor of
    # this decimal still scales to exactly 2.5 and must format as .03.
    (0.025, ("0.03", "0.03", "0.03")),
])
def test_all_native_cent_fields_round_original_binary_metric(level, tokens):
    for value, token in zip(_neighbors(level), tokens, strict=True):
        net = _report_row(render_netting_exposure, dict.fromkeys(NET_FIELDS, value))
        assert tuple(net[field] for field in NET_FIELDS) == (token,) * len(NET_FIELDS)
        trade = _report_row(render_trade_exposure, dict.fromkeys(TRADE_FIELDS, value))
        assert trade["TimeWeightedBaselEPE"] == trade["TimeWeightedBaselEEPE"] == token


def test_native_negative_cent_neighbors_and_rounded_zero_are_signed_correctly():
    for value, token in zip(_neighbors(-0.625), ("-0.63", "-0.63", "-0.62"), strict=True):
        row = _report_row(render_netting_exposure,
                          dict.fromkeys(NET_FIELDS, 0.0) | {"ExpectedCollateral": value})
        assert row["ExpectedCollateral"] == token
    row = _report_row(render_netting_exposure, dict.fromkeys(NET_FIELDS, 0.0) | {"ExpectedCollateral": -0.004})
    assert row["ExpectedCollateral"] == "0.00"
    row = _report_row(render_trade_exposure, dict.fromkeys(TRADE_FIELDS, 0.0) | {"AllocatedEPE": -0.49})
    assert row["AllocatedEPE"] == "0"
