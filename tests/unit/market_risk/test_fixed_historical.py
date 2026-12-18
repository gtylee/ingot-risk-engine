from datetime import date, datetime, timezone

import QuantLib as ql
import pytest

from ingot.adapters.risk_inputs.ore_fixed_historical import _read_window, _window
from ingot.errors import UnsupportedInputError


START, END = date(2016, 12, 30), date(2017, 1, 17)
ASOF = date(2019, 12, 30)
CUTOFF = datetime(2019, 12, 30, 23, tzinfo=timezone.utc)
AVAILABLE = datetime(2017, 1, 18, 12, tzinfo=timezone.utc)
KEYS = ("DiscountCurve/EUR/0", "FXSpot/USDEUR/0")


def test_first_native_window_and_future_availability():
    calendar = ql.UnitedStates(ql.UnitedStates.Settlement)
    _window(calendar, 10, END, ASOF, START, END, AVAILABLE, CUTOFF, ASOF)
    with pytest.raises(UnsupportedInputError, match="unavailable"):
        _window(calendar, 10, END, ASOF, START, END,
                datetime(2019, 12, 31, 1, tzinfo=timezone.utc), CUTOFF, ASOF)
    with pytest.raises(UnsupportedInputError, match="calendar"):
        _window(calendar, 9, END, ASOF, START, END, AVAILABLE, CUTOFF, ASOF)


@pytest.mark.parametrize("fault", ["reordered", "short", "duplicate", "missing"])
def test_historical_window_rejects_bad_inventory(tmp_path, fault):
    path = tmp_path / "scenarios.csv"
    columns = KEYS[::-1] if fault == "reordered" else KEYS
    end = "17/01/2017,1,1,.98,.91\n"
    if fault == "missing":
        end = ""
    elif fault == "short":
        end = "17/01/2017,1,1,.98\n"
    elif fault == "duplicate":
        end *= 2
    path.write_text("Date,Scenario,Numeraire," + ",".join(columns) + "\n30/12/2016,1,1,.99,.92\n" + end)
    with pytest.raises(UnsupportedInputError):
        _read_window(path, KEYS, START, END)


def test_historical_window_reads_both_oriented_closes(tmp_path):
    path = tmp_path / "scenarios.csv"
    path.write_text("Date,Scenario,Numeraire," + ",".join(KEYS)
                    + "\n30/12/2016,1,1,.99,.92\n17/01/2017,1,1,.98,.91\n")
    assert _read_window(path, KEYS, START, END) == ((.99, .92), (.98, .91))
