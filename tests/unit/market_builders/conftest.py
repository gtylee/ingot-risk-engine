import QuantLib as ql
import pytest


@pytest.fixture
def historical_curve_asof():
    """Keep relative helpers and lazy bootstrap on the same historical date."""
    asof = ql.Date(5, 2, 2016)
    with ql.SavedSettings():
        ql.Settings.instance().evaluationDate = asof
        yield asof
