from datetime import date
from math import exp
from pathlib import Path

import pytest

from ingot.adapters.market_inputs.raw_funding import (
    FundingCurveRole, build_raw_funding_views,
)
from ingot.errors import UnsupportedInputError


FIXTURE = Path(__file__).resolve().parents[3] / "fixtures/raw_funding_usd"
ASOF = date(2026, 1, 5)
DATES = (ASOF, date(2027, 1, 5), date(2028, 1, 5))
ROLES = tuple(FundingCurveRole(
    name=name, currency="USD", quote_family=name,
    convention_id="USD-ZERO-CONTINUOUS", curve_day_counter="A365")
    for name in ("OIS", "BORROW", "LEND"))


def test_currency_and_quote_roles_are_explicit_and_permutable():
    views, digests = build_raw_funding_views(
        asof=ASOF, quote_file=FIXTURE / "quotes.txt",
        conventions_file=FIXTURE / "conventions.xml", dates=DATES, roles=ROLES)
    assert set(views) == {"OIS", "BORROW", "LEND"}
    assert set(digests) == set(views)
    one_year = date(2027, 1, 5)
    assert views["OIS"].discount_date(one_year) == pytest.approx(exp(-0.02 * 365 / 365))
    assert views["BORROW"].discount_date(one_year) == pytest.approx(exp(-0.03 * 365 / 365))
    assert views["LEND"].discount_date(one_year) == pytest.approx(exp(-0.015 * 365 / 365))
    assert len({view.source_identity for view in views.values()}) == 3


def test_missing_selected_convention_fails_closed():
    roles = tuple(FundingCurveRole(
        name=role.name, currency=role.currency, quote_family=role.quote_family,
        convention_id="MISSING-ZERO", curve_day_counter=role.curve_day_counter)
        for role in ROLES)
    with pytest.raises(UnsupportedInputError, match="exactly one zero convention"):
        build_raw_funding_views(asof=ASOF, quote_file=FIXTURE / "quotes.txt",
            conventions_file=FIXTURE / "conventions.xml", dates=DATES, roles=roles)


def test_currency_mismatch_cannot_backfill_from_another_market():
    roles = tuple(FundingCurveRole(
        name=role.name, currency="GBP", quote_family=role.quote_family,
        convention_id=role.convention_id, curve_day_counter=role.curve_day_counter)
        for role in ROLES)
    with pytest.raises(UnsupportedInputError, match="needs at least two"):
        build_raw_funding_views(asof=ASOF, quote_file=FIXTURE / "quotes.txt",
            conventions_file=FIXTURE / "conventions.xml", dates=DATES, roles=roles)
