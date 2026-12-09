"""Explicit scoped stress coordinates and immutable dependence geometry."""
from dataclasses import replace
from datetime import date
from math import exp

import numpy as np
import pytest

from ingot import FXForward, Portfolio, Swap, SwapLeg, BondContract, EquityOptionContract
from ingot.domain.risk_objective import RiskAxis
from ingot.risk_factors import RiskFactorDefinition, RiskFactorKey, RiskFactorRegistry, QuoteKey, BuiltNodeKey
from ingot.risk_factors.native_keys import native_zero_node_definition
from ingot.stress import (
    BasisPoints, Percent, LogPercent, RatesLimit, CreditLimit, EquityLimit, FxLimit,
    VolatilityLimit, StressLimits, StressFactorMetadata, StressMarket, StressDomain,
    HistoricalDependence, JointStressConstraint,
)


ASOF, END = date(2025, 1, 2), date(2035, 1, 2)


def _rate(ccy, trade_id):
    return Swap(trade_id, "cp", "net", (
        SwapLeg(True, ccy, 1e6, "fixed", ASOF, END, "1Y", "NullCalendar",
                "Following", "Following", "ACT/365F", fixed_rate=.035),
    ))


def _definition(kind, qualifier, *, label=None, unit, currency, coord=None):
    key = RiskFactorKey(kind, qualifier, coord or {})
    return RiskFactorDefinition(key, label or kind.casefold(), unit, currency,
                                "explicit-test-factor", QuoteKey(f"TEST/{qualifier}/{kind}"))


def _sources():
    book = Portfolio((
        _rate("USD", "usd"), _rate("JPY", "jpy"),
        BondContract("fin-bond", "S1", "USD", ASOF, END, 0, "NullCalendar",
                     100., 100., "usd-disc", credit_curve_id="fin-credit"),
        BondContract("ind-bond", "S2", "USD", ASOF, END, 0, "NullCalendar",
                     100., 100., "usd-disc", credit_curve_id="ind-credit"),
        EquityOptionContract("eq", "cp", "net", "EU-index", "EUR", END, "Call", 100., 10.),
        FXForward("fx", "cp", "net", END, "USD", 10_000., "JPY", 1_400_000.),
    ))
    defs = (
        native_zero_node_definition("usd-disc", "USD", date(2027, 1, 2)),
        native_zero_node_definition("usd-disc", "USD", END),
        native_zero_node_definition("jpy-disc", "JPY", date(2030, 1, 2)),
        _definition("CREDIT_SPREAD", "fin-credit", unit="decimal_rate", currency="USD",
                    coord={"pillar": "5Y"}),
        _definition("CREDIT_SPREAD", "ind-credit", unit="decimal_rate", currency="USD",
                    coord={"pillar": "5Y"}),
        _definition("EQUITY_SPOT", "EU-index", unit="EUR_per_share", currency="EUR"),
        _definition("FX_SPOT", "USDJPY", unit="JPY_per_USD", currency="JPY"),
        _definition("EQUITY_VOLATILITY", "EU-index", unit="decimal_volatility", currency="EUR"),
    )
    u2, u10, j5, fin, ind, equity, fx, vol = (d.key for d in defs)
    keys = (u2, u10, j5, fin, ind, equity, fx, vol)
    metadata = {
        u2: StressFactorMetadata(tenor="2Y"),
        u10: StressFactorMetadata(tenor="10Y"),
        j5: StressFactorMetadata(tenor="5Y"),
        fin: StressFactorMetadata(sector="Financials", rating="BBB", issuer="Bank A"),
        ind: StressFactorMetadata(sector="Industrials", rating="A", issuer="Issuer B"),
        equity: StressFactorMetadata(region="Europe"),
    }
    dependencies = {
        "usd": (u2, u10), "jpy": (j5,),
        "fin-bond": (u2, u10, fin), "ind-bond": (u2, u10, ind),
        "eq": (equity, vol), "fx": (u2, j5, fx),
    }
    return (book, RiskFactorRegistry(defs), dict(zip(keys, (.03, .04, -.002, .01, .015, 100., 150., .25))),
            dependencies, metadata, keys)


def _market(*, metadata_override=None, base_override=None):
    book, registry, levels, dependencies, metadata, keys = _sources()
    if metadata_override is not None:
        metadata = metadata_override
    if base_override is not None:
        levels.update(base_override)
    market = StressMarket.from_registry(
        portfolio=book, registry=registry, base_values=levels, trade_factors=dependencies,
        metadata=metadata, reporting_currency="USD", provenance="declared synthetic factor mappings",
    )
    return book, market, keys


def _rules():
    return [
        RatesLimit(move=BasisPoints(-150, 150)),
        RatesLimit(currency="JPY", move=BasisPoints(-50, 100)),
        RatesLimit(currency="USD", tenor="10Y", move=BasisPoints(-75, 75)),
        CreditLimit(move=BasisPoints(0, 200)),
        CreditLimit(sector="Financials", rating="BBB", move=BasisPoints(0, 350)),
        EquityLimit(region="Europe", move=Percent(-30, 10)),
        FxLimit(pair="USDJPY", move=Percent(-10, 10)),
        VolatilityLimit(kind="EQUITY_VOLATILITY", move=LogPercent(-20, 20)),
    ]


def test_user_scoped_limits_compile_exact_physical_coordinates_and_audit():
    book, market, keys = _market()
    u2, u10, j5, fin, ind, equity, fx, vol = keys
    domain = StressDomain.from_portfolio(portfolio=book, market=market, limits=_rules())
    effective = {row.key: row for row in domain.effective_limits}
    assert (effective[u2].lower, effective[u2].upper) == (-150, 150)
    assert (effective[u10].lower, effective[u10].upper) == (-75, 75)
    assert (effective[j5].lower, effective[j5].upper) == (-50, 100)
    assert effective[fin].upper == 350 and effective[ind].upper == 200
    assert effective[u10].matched_rule_indices == (0, 2)
    assert effective[u10].winning_rule_indices == (2,)
    assert effective[fin].matched_rule_indices == (3, 4)
    assert effective[fin].winning_rule_indices == (4,)
    assert effective[fx].key.qualifier == "USD/JPY"
    assert effective[equity].coordinate_unit == "percent"
    assert effective[vol].coordinate_unit == "log_percent"
    vector = dict(zip(keys, (50., 75., -50., 350., 200., -30., -10., 20.)))
    levels = domain.scenario_values(vector)
    assert levels[u2] == pytest.approx(.035)
    assert levels[u10] == pytest.approx(.0475)
    assert levels[j5] == pytest.approx(-.007)
    assert levels[fin] == pytest.approx(.045)
    assert levels[ind] == pytest.approx(.035)
    assert levels[equity] == pytest.approx(70.)
    assert levels[fx] == pytest.approx(135.)
    assert levels[vol] == pytest.approx(.25 * exp(.20))
    assert domain.severity(vector) == 1.0
    assert domain.severity_kind == "declared_box_gauge"
    assert dict(domain.scenario_values([0.] * len(keys))) == dict(market.base_values)
    with pytest.raises(TypeError):
        levels[u2] = .05
    with pytest.raises(ValueError, match="outside"):
        domain.scenario_values({**vector, u10: 75.001})


def test_proper_scope_inclusion_not_rule_order_or_count():
    book, market, keys = _market()
    j5 = keys[2]
    rules = _rules()
    # Currency and tenor restrictions overlap but neither dominates.
    with pytest.raises(ValueError, match="incomparable"):
        StressDomain.from_portfolio(portfolio=book, market=market,
            limits=rules + [RatesLimit(tenor="5Y", move=BasisPoints(-20, 20))])
    all_rules = rules + [
        RatesLimit(tenor="5Y", move=BasisPoints(-20, 20)),
        RatesLimit(currency="JPY", tenor="5Y", move=BasisPoints(-10, 10)),
    ]
    one = StressDomain.from_portfolio(portfolio=book, market=market, limits=all_rules)
    other = StressDomain.from_portfolio(portfolio=book, market=market, limits=list(reversed(all_rules)))
    row = next(row for row in one.effective_limits if row.key == j5)
    assert row.move == BasisPoints(-10, 10)
    assert one.lower == other.lower and one.upper == other.upper
    assert one.identity != other.identity  # ordered authored audit differs
    duplicate = rules + [RatesLimit(currency="JPY", move=BasisPoints(-50, 100))]
    same = StressDomain.from_portfolio(portfolio=book, market=market, limits=duplicate)
    row = next(row for row in same.effective_limits if row.key == j5)
    assert row.winning_rule_indices == (1, 8)
    with pytest.raises(ValueError, match="conflicting"):
        StressDomain.from_portfolio(portfolio=book, market=market,
            limits=rules + [RatesLimit(currency="JPY", move=BasisPoints(-1, 1))])


def test_missing_unknown_metadata_and_wrong_oriented_pair_are_not_silently_ignored():
    _, _, _, _, metadata, keys = _sources()
    del metadata[keys[1]]
    book, market, _ = _market(metadata_override=metadata)
    with pytest.raises(ValueError, match="missing selector metadata"):
        StressDomain.from_portfolio(portfolio=book, market=market, limits=_rules())
    book, market, _ = _market()
    wrong = [rule for rule in _rules() if type(rule) is not FxLimit] + [
        FxLimit(pair="JPYUSD", move=Percent(-10, 10))
    ]
    with pytest.raises(ValueError, match="no effective"):
        StressDomain.from_portfolio(portfolio=book, market=market, limits=wrong)
    with pytest.raises(ValueError, match="match no active"):
        StressDomain.from_portfolio(portfolio=book, market=market,
            limits=_rules() + [RatesLimit(currency="CHF", move=BasisPoints(-10, 10))])


def test_portfolio_source_and_registry_are_exact_snapshots():
    book, registry, levels, dependencies, metadata, keys = _sources()
    market = StressMarket.from_registry(
        portfolio=book, registry=registry, base_values=levels, trade_factors=dependencies,
        metadata=metadata, reporting_currency="USD", provenance="exact declaration")
    levels[keys[0]] = 999.
    metadata[keys[0]] = StressFactorMetadata(tenor="30Y")
    dependencies["usd"] = ()
    registry.register(_definition("EQUITY_SPOT", "Other", unit="USD", currency="USD"))
    assert market.base_values[keys[0]] == .03
    assert market.metadata[keys[0]].tenor == "2Y"
    assert market.trade_factors["usd"] == keys[:2]
    assert len(market.risk_axis.keys) == len(keys)
    altered = Portfolio((replace(book.trades[0], legs=(replace(book.trades[0].legs[0], fixed_rate=.05),)),
                         *book.trades[1:]))
    with pytest.raises(ValueError, match="different exact portfolio"):
        StressDomain.from_portfolio(portfolio=altered, market=market, limits=_rules())


@pytest.mark.parametrize("kind", ["wrong_unit", "unknown_factor", "bad_vol", "bad_relative", "bad_metadata"])
def test_incompatible_units_and_source_definitions_fail_closed(kind):
    book, market, keys = _market()
    rules = _rules()
    if kind == "wrong_unit":
        rules[6] = FxLimit(pair="USDJPY", move=BasisPoints(-5, 5))
        match = "additive basis points"
    elif kind == "bad_vol":
        rules[-1] = VolatilityLimit(move=BasisPoints(-2600, 20))
        match = "inadmissible physical"
    elif kind == "bad_relative":
        rules[1] = RatesLimit(currency="JPY", move=Percent(-5, 5))
        match = "positive base"
    else:
        book, registry, values, dependencies, metadata, original_keys = _sources()
        if kind == "unknown_factor":
            unknown = _definition("DEFAULT_PROBABILITY", "unknown", unit="decimal", currency="USD")
            registry.register(unknown)
            values[unknown.key] = .01
            dependencies["fin-bond"] += (unknown.key,)
            match = "unsupported stress factor"
        else:
            metadata[original_keys[6]] = StressFactorMetadata(pair="JPYUSD")
            match = "conflicting pair metadata"
        market = StressMarket.from_registry(
            portfolio=book, registry=registry, base_values=values, trade_factors=dependencies,
            metadata=metadata, reporting_currency="USD", provenance="synthetic")
    with pytest.raises(ValueError, match=match):
        StressDomain.from_portfolio(portfolio=book, market=market, limits=rules)


def test_joint_constraints_and_history_are_independent_of_optimizer():
    book, market, keys = _market()
    u2, u10 = keys[:2]
    preliminary = StressDomain.from_portfolio(portfolio=book, market=market, limits=_rules())
    units = preliminary.coordinate_units
    rng = np.random.default_rng(1597)
    rows = rng.normal(size=(101, len(keys))) * np.array(
        [20. if unit == "basis_points" else 5. for unit in units])
    covariance = np.cov(rows, rowvar=False, ddof=1)
    history = HistoricalDependence.from_history(
        risk_axis=market.risk_axis, coordinate_units=units, observations=rows, radius=8.,
        provenance="synthetic dated movement rows for unit test (not actual market history)")
    np.testing.assert_allclose(history.covariance.array, covariance, rtol=1e-14, atol=1e-12)
    assert history.sample_count == 101 and history.rank == len(keys)
    saved = history.covariance.array.copy()
    rows[:] = 999.
    np.testing.assert_array_equal(history.covariance.array, saved)
    with pytest.raises(ValueError):
        history.covariance.array.setflags(write=True)
    slope = JointStressConstraint(
        name="USD steepening", coefficients={u10: 1., u2: -1.},
        units={u10: "basis_points", u2: "basis_points"}, lower=-20., upper=20.)
    domain = StressDomain.from_portfolio(
        portfolio=book, market=market, limits=_rules(), dependence=history, joint_constraints=(slope,))
    assert domain.severity_kind == "historical_mahalanobis"
    candidate = dict.fromkeys(keys, 0.)
    candidate.update({u2: 10., u10: 25.})
    assert domain.contains(candidate)
    ordered = np.array(domain.coordinates(candidate))
    expected = np.sqrt(ordered @ np.linalg.solve(saved, ordered))
    assert domain.severity(candidate) == pytest.approx(expected, rel=1e-12)
    assert not domain.contains({**candidate, u10: 31.})
    # Nonzero anchor can explicitly prove a region excluding the base.
    restricted = replace(slope, lower=10.)
    with pytest.raises(ValueError, match="feasible anchor"):
        StressDomain.from_portfolio(portfolio=book, market=market, limits=_rules(),
                                   joint_constraints=(restricted,))
    accepted = StressDomain.from_portfolio(portfolio=book, market=market, limits=_rules(),
                                           joint_constraints=(restricted,), feasible_anchor=candidate)
    assert accepted.contains(candidate)
    impossible = replace(slope, lower=500., upper=None)
    with pytest.raises(ValueError, match="feasible anchor"):
        StressDomain.from_portfolio(portfolio=book, market=market, limits=_rules(),
                                   joint_constraints=(impossible,), feasible_anchor=candidate)
    with pytest.raises(ValueError, match="coordinate units"):
        StressDomain.from_portfolio(portfolio=book, market=market, limits=_rules(),
            joint_constraints=(replace(slope, units={u10: "percent", u2: "basis_points"}),))
    wrong_units = tuple("percent" if unit == "basis_points" else unit for unit in units)
    with pytest.raises(ValueError, match="axis or coordinate units"):
        StressDomain.from_portfolio(portfolio=book, market=market, limits=_rules(),
                                   dependence=replace(history, coordinate_units=wrong_units))


def test_singular_dependence_is_constrained_to_covariance_range():
    _, market, _ = _market()
    axis = RiskAxis(market.risk_axis.definitions[:2])
    common = dict(risk_axis=axis, coordinate_units=("basis_points", "basis_points"),
                  radius=1.5, provenance="explicit singular covariance fixture")
    dependence = HistoricalDependence(covariance=[[4., 4.], [4., 4.]], **common)
    assert dependence.rank == 1
    assert dependence.severity([2., 2.]) == pytest.approx(1.)
    assert dependence.contains([2., 2.])
    assert dependence.severity([2., -2.]) == float("inf")
    assert not dependence.contains([2., -2.])
    zero = HistoricalDependence(covariance=np.zeros((2, 2)), **common)
    assert zero.contains([0., 0.]) and not zero.contains([1e-14, 0.])
    for matrix in ([[1., .1], [.2, 1.]], [[1., 2.], [2., 1.]],
                   [[1., np.nan], [np.nan, 1.]], np.ma.array(np.eye(2), mask=False)):
        with pytest.raises(ValueError):
            HistoricalDependence(covariance=matrix, **common)
    with pytest.raises(ValueError):
        dependence.severity([np.nan, 0.])
    with pytest.raises(ValueError):
        dependence.severity([True, 0.])


def test_constructor_and_candidate_shape_guards():
    for invalid in (BasisPoints, Percent, LogPercent):
        with pytest.raises(ValueError):
            invalid(10, -10)
        with pytest.raises(ValueError):
            invalid(float("inf"), float("inf"))
        with pytest.raises(ValueError):
            invalid(True, 1)
    with pytest.raises(ValueError):
        Percent(-100, 1)
    book, market, keys = _market(base_override={_market()[2][2]: -0.0})
    domain = StressDomain.from_portfolio(portfolio=book, market=market, limits=StressLimits(tuple(_rules())))
    assert domain.scenario_values([0.] * len(keys))[keys[2]].hex() == (-0.).hex()
    for vector in ([0.] * (len(keys)-1), [True] * len(keys), np.ma.array(np.zeros(len(keys)), mask=False),
                   {key: 0. for key in keys[:-1]}):
        with pytest.raises(ValueError):
            domain.scenario_values(vector)


def test_mixed_unit_covariance_psd_checks_small_variance_blocks_independently():
    _, market, _ = _market()
    axis = RiskAxis(market.risk_axis.definitions[:3])
    common = dict(risk_axis=axis, coordinate_units=("basis_points", "percent", "log_percent"),
                  radius=10., provenance="explicit mixed scale covariance fixture")
    # A raw absolute eigenvalue tolerance scaled by the largest rate axis
    # would incorrectly accept either small invalid block as roundoff.
    for bad in (np.diag([1e12, -1e-8, 1e-8]),
                [[1e12, 0., 0.], [0., 1e-8, 2e-8], [0., 2e-8, 1e-8]],
                [[1e12, 0., 0.], [0., 0., 1e-12], [0., 1e-12, 1e-8]]):
        with pytest.raises(ValueError):
            HistoricalDependence(covariance=bad, **common)
    valid = HistoricalDependence(covariance=np.diag([1e12, 1e-8, 1e-8]), **common)
    assert valid.rank == 3
    assert valid.severity([1e6, 1e-4, 1e-4]) == pytest.approx(np.sqrt(3.))
    assert valid.contains([1e6, 1e-4, 1e-4])


def test_stress_market_fx_axis_must_be_an_independent_oriented_forest():
    book = Portfolio((FXForward("fx", "cp", "net", END, "USD", 10_000., "EUR", 9_000.),))

    def spot(pair_text, identifier, level, *, coordinate=None, unit=None):
        key = RiskFactorKey("FX_SPOT", pair_text, coordinate or {})
        base, quote = key.qualifier.split("/")
        return (RiskFactorDefinition(
            key, "spot", unit or f"{quote}_per_{base}", quote, "fx",
            QuoteKey(identifier),
        ), level)

    def build(*rows):
        definitions, levels = zip(*rows, strict=True)
        return StressMarket.from_registry(
            portfolio=book, registry=RiskFactorRegistry(definitions),
            base_values={d.key: value for d, value in rows},
            trade_factors={"fx": tuple(d.key for d in definitions)},
            reporting_currency="USD", provenance="explicit FX tree fixture",
        )

    usd_eur = spot("USDEUR", "usd-eur", .9)
    eur_usd = spot("EURUSD", "eur-usd", 1/.9)
    duplicate = spot("USDEUR", "alternate-usd-eur", .9, coordinate={"venue": "second"})
    eur_jpy = spot("EURJPY", "eur-jpy", 160.)
    usd_jpy = spot("USDJPY", "usd-jpy", 144.)
    for invalid in ((usd_eur, eur_usd), (usd_eur, duplicate)):
        with pytest.raises(ValueError, match="duplicate or reciprocal"):
            build(*invalid)
    # Even a numerically consistent base cross cannot subsequently be
    # independently shocked without breaking triangular consistency.
    with pytest.raises(ValueError, match="cycle"):
        build(usd_eur, eur_jpy, usd_jpy)
    with pytest.raises(ValueError, match="unsupported stress factor kind/unit"):
        build(spot("USDEUR", "wrong-orientation", .9, unit="USD_per_EUR"))

    tree = build(usd_eur, eur_jpy)
    domain = StressDomain.from_portfolio(portfolio=book, market=tree,
        limits=[FxLimit(move=Percent(-10, 10))])
    levels = domain.scenario_values({usd_eur[0].key: 10., eur_jpy[0].key: -5.})
    # The adapter must derive the dependent USD/JPY as the product.
    assert levels[usd_eur[0].key] * levels[eur_jpy[0].key] == pytest.approx(150.48)
    # Disconnected independent components are also acceptable.
    forest = build(usd_eur, spot("CHFJPY", "chf-jpy", 170.))
    assert len(forest.risk_axis.keys) == 2


def test_native_curve_quote_and_own_zero_node_cannot_both_be_active():
    from ingot.risk_factors.native_keys import native_quote_definition

    book = Portfolio((_rate("USD", "swap"),))
    node = native_zero_node_definition("usd-disc", "USD", END)
    raw = native_quote_definition("usd-disc", "USD", "10Y-swap")
    projection = native_quote_definition("usd-proj", "USD", "10Y-swap")

    def build(*definitions):
        return StressMarket.from_registry(
            portfolio=book, registry=RiskFactorRegistry(definitions),
            base_values={d.key: .04 for d in definitions},
            trade_factors={"swap": tuple(d.key for d in definitions)},
            reporting_currency="USD", provenance="explicit curve representations",
        )

    with pytest.raises(ValueError, match="quotes and built zero nodes for the same curve"):
        build(node, raw)
    # The explicit identity, not currency or tenor alone, defines a
    # duplicate representation. Dependency handling across different
    # curves still belongs to the caller's exact joint repricer.
    mixed = build(node, projection)
    assert len(mixed.risk_axis.keys) == 2


def test_zero_radius_origin_and_tiny_covariance_range_moves_are_not_free():
    _, market, _ = _market()
    axis = RiskAxis(market.risk_axis.definitions[:2])
    common = dict(risk_axis=axis, coordinate_units=("basis_points",)*2,
                  covariance=[[1., 1.], [1., 1.]], provenance="singular covariance fixture")
    zero = HistoricalDependence(radius=0., **common)
    assert zero.contains([0., -0.])
    for tiny in ([1e-300, -1e-300], [1e-300, 1e-300], [1e-15, -1e-15]):
        assert not zero.contains(tiny)
    positive = HistoricalDependence(radius=1., **common)
    assert positive.severity([1e-300, 1e-300]) == pytest.approx(1e-300, rel=1e-12, abs=0.)
    assert positive.severity([1e-300, -1e-300]) == float("inf")
    assert not positive.contains([1e-15, -1e-15])
