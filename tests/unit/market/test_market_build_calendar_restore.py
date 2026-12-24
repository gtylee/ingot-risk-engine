from datetime import date
from types import SimpleNamespace

import QuantLib as ql
import pytest

from ingot.market.build import build_market_from_snapshot


def test_evaluation_date_is_restored_when_date_observer_raises(monkeypatch):
    old_date = ql.Date(4, ql.February, 2016)
    requested_date = ql.Date(5, ql.February, 2016)

    class ObservedSettings:
        def __init__(self):
            self._date = old_date
            self._raise_once = True

        @property
        def evaluationDate(self):
            return self._date

        @evaluationDate.setter
        def evaluationDate(self, value):
            self._date = value
            if value == requested_date and self._raise_once:
                self._raise_once = False
                raise RuntimeError("evaluation-date observer failed")

    settings = ObservedSettings()
    monkeypatch.setattr(ql.Settings, "instance", lambda: settings)
    request = SimpleNamespace(context=SimpleNamespace(asof=date(2016, 2, 5)))

    with pytest.raises(RuntimeError, match="evaluation-date observer failed"):
        build_market_from_snapshot(request, object())
    assert settings.evaluationDate == old_date
