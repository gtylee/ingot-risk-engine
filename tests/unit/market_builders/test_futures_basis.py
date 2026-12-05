from datetime import date

import QuantLib as ql
import pytest

from ingot.market_builders.basis import BasisQuote, build_ibor_basis_snapshot
from ingot.market_builders.futures import FutureQuote, build_imm_future_snapshot
from ingot.market_graph import CacheInputError


ASOF = date(2026, 1, 5)


def _basis(**changes):
    known = {"asof": ASOF, "currency": "EUR", "index_name": "EUR-EURIBOR-6M",
             "day_counter": "A360", "knots": ((ASOF, 1.), (date(2031, 1, 5), .88))}
    data = dict(asof=ASOF, quotes=(BasisQuote("b1", "2Y", .001),),
                base_index_name="EUR-EURIBOR-3M", other_index_name="EUR-EURIBOR-6M",
                bootstrap_base_curve=True, known_projection_snapshot=known,
                discount_snapshot={k: v for k, v in known.items() if k != "index_name"},
                settlement_days=2, calendar="TARGET", convention="ModifiedFollowing",
                end_of_month=False, base_payment_frequency="3M",
                other_payment_frequency="6M", basis_on_base_leg=True)
    data.update(changes)
    return build_ibor_basis_snapshot(**data)


def test_imm_future_contract_price_convexity_and_global_setting_restore():
    old = ql.Settings.instance().evaluationDate
    result = build_imm_future_snapshot(ASOF, (
        FutureQuote("mar", "EUR-EURIBOR-3M", date(2026, 3, 18), 97.5, .0002),
        FutureQuote("jun", "EUR-EURIBOR-3M", date(2026, 6, 17), 97.4, .0001)),
        index_name="EUR-EURIBOR-3M")
    assert ql.Settings.instance().evaluationDate == old
    assert result["diagnostics"][0][1] == date(2026, 6, 18)
    assert all(abs(row[2]) <= 1e-10 for row in result["diagnostics"])
    assert result["quote_scale"] == "price_points_100_minus_rate"
    assert result["convexity_unit"] == "decimal_rate"


def test_basis_actual_swap_annuity_reprices_quote_and_maps_target_curve():
    result = _basis()
    assert result["index_name"] == "EUR-EURIBOR-3M"
    assert result["known_index_name"] == "EUR-EURIBOR-6M"
    assert result["diagnostics"][0][1] == date(2028, 1, 7)
    assert abs(result["diagnostics"][0][2]) <= 1e-10


def test_duplicate_pillars_and_unsupported_basis_variants_fail_closed():
    future = FutureQuote("one", "EUR-EURIBOR-3M", date(2026, 3, 18), 97.5)
    with pytest.raises(CacheInputError, match="duplicate futures pillar"):
        build_imm_future_snapshot(ASOF, (future, FutureQuote("two", future.index_name,
                                  future.imm_date, 97.4)), index_name=future.index_name)
    with pytest.raises(CacheInputError, match="non-IMM"):
        build_imm_future_snapshot(ASOF, (FutureQuote("bad", future.index_name,
                                  date(2026, 3, 19), 97.5),), index_name=future.index_name)
    with pytest.raises(CacheInputError, match="duplicate basis pillar"):
        _basis(quotes=(BasisQuote("one", "2Y", .001), BasisQuote("two", "2Y", .002)))
    with pytest.raises(CacheInputError, match="subperiod"):
        _basis(subperiod_coupon_type="Compounding")
    with pytest.raises(CacheInputError, match="subperiod"):
        _basis(base_payment_frequency="6M")
    with pytest.raises(CacheInputError, match="subperiod"):
        _basis(basis_on_base_leg=False)
    with pytest.raises(CacheInputError, match="known projection"):
        _basis(bootstrap_base_curve=False)
