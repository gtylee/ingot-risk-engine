from datetime import date
from pathlib import Path
from types import SimpleNamespace

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.ore_helper_fixings import (
    selected_curve_history, selected_index_history,
)
from ingot.adapters.ore_fixing_selection import select_fixing_source
from ingot.conventions.indices import make_index


def _spec():
    quote = SimpleNamespace(quote_id="EUR/2Y", tenor="2Y", index_tenor="6M")
    swap = SimpleNamespace(index_name="EUR-EURIBOR-6M")
    segment = SimpleNamespace(
        quote_ids=(quote.quote_id,), deposit=None, ois=None, fra=None, swap=swap,
        future=None, average_ois=None, tenor_basis=None,
    )
    return SimpleNamespace(quote_specs=(quote,), helper_segments=(segment,), index_overrides={})


def _rows(index):
    return {day: value for day, value in zip(
        index.timeSeries().dates(), index.timeSeries().values(), strict=True)}


def test_selected_curve_history_applies_only_admitted_fixings_and_restores_on_all_paths(
        tmp_path: Path) -> None:
    asof = date(2016, 2, 5)
    source = tmp_path / "fixings.txt"
    source.write_text("2016-02-05 EUR-EURIBOR-6M 0.04000\n", encoding="utf-8")
    cutoff = select_fixing_source(source, asof=asof, imply_today=True, cutoff=asof)
    omitted = select_fixing_source(source, asof=asof, imply_today=True, cutoff=None)
    index = make_index("EUR-EURIBOR-6M")
    q_asof = ql.Date.from_date(asof)
    index.clearFixings()
    index.addFixing(q_asof, 0.00123)
    sentinel = {q_asof: 0.00123}

    with selected_curve_history(_spec(), cutoff):
        assert _rows(index) == {q_asof: 0.04}
    assert _rows(index) == sentinel

    with selected_curve_history(_spec(), omitted):
        assert q_asof not in _rows(index)
    assert _rows(index) == sentinel

    with selected_curve_history(_spec(), cutoff):
        assert _rows(index) == {q_asof: 0.04}
    assert _rows(index) == sentinel

    with pytest.raises(RuntimeError, match="forced helper error"):
        with selected_curve_history(_spec(), cutoff):
            raise RuntimeError("forced helper error")
    assert _rows(index) == sentinel
    index.clearFixings()


def test_rejected_selected_fixing_on_temporary_holiday_preserves_prior_history(
        tmp_path: Path) -> None:
    asof = date(2016, 2, 5)
    source = tmp_path / "fixings.txt"
    source.write_text("2016-02-05 EUR-EURIBOR-6M 0.04000\n", encoding="utf-8")
    selection = select_fixing_source(source, asof=asof, imply_today=True, cutoff=asof)
    index = make_index("EUR-EURIBOR-6M")
    q_day = ql.Date.from_date(asof)
    index.clearFixings()
    index.addFixing(q_day, 0.0123)
    original = {q_day: 0.0123}
    calendar = index.fixingCalendar()
    calendar.addHoliday(q_day)
    try:
        with pytest.raises(RuntimeError, match="invalid fixing"):
            with selected_curve_history(_spec(), selection):
                pass
        assert _rows(index) == original
        assert index.hasHistoricalFixing(q_day)
    finally:
        calendar.removeHoliday(q_day)
        index.clearFixings()


def test_helper_rejects_invalid_weekend_fixing_without_widening_policy(
        tmp_path: Path) -> None:
    asof = date(2016, 2, 6)
    source = tmp_path / "fixings.txt"
    source.write_text("2016-02-06 EUR-EURIBOR-6M 0.04000\n", encoding="utf-8")
    selection = select_fixing_source(source, asof=asof, imply_today=True, cutoff=asof)
    index = make_index("EUR-EURIBOR-6M")
    prior_day = ql.Date(5, ql.February, 2016)
    index.clearFixings()
    index.addFixing(prior_day, 0.0123)
    with pytest.raises(RuntimeError, match="invalid fixing"):
        with selected_index_history(index, selection, "EUR-EURIBOR-6M"):
            pass
    assert _rows(index) == {prior_day: 0.0123}
    index.clearFixings()
