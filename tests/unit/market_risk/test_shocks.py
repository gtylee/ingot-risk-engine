"""Physical factor identity, units, independence, and immutable shock inputs."""
from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from ingot.market.fx_spot import FxSpotQuote
from ingot.market_risk.shocks import MarketShockBatch, ShockAxis
from ingot.risk_factors import BuiltNodeKey, QuoteKey, RiskFactorDefinition, RiskFactorKey
from ingot.risk_factors.native_keys import native_quote_definition, native_zero_node_definition


ASOF = date(2024, 1, 3)
RAW = native_quote_definition("GBP-OIS", "GBP", "overnight-1Y")
NODE = native_zero_node_definition("USD-discount", "USD", date(2027, 1, 4))
SPOT = FxSpotQuote("GBP", "USD", 1.25, "test quote", ASOF).definition


def _batch(**updates):
    values = dict(
        scenario_ids=("loss", "gain", "zero-mass"),
        axes=(ShockAxis(NODE, "absolute"), ShockAxis(RAW, "relative"), ShockAxis(SPOT, "relative")),
        shocks=[[.0001, .10, -.16], [-.0002, -.2, .08], [0., 0., 0.]],
        weights=[3., 7., 0.],
        base_values={RAW.key: -.02, NODE.key: .04, SPOT.key: 1.25},
        base_id="prior-close-2024-01-03", reporting_currency="usd",
        provenance="constructed joint P scenarios", measure="P",
    )
    return MarketShockBatch(**(values | updates))


def test_currency_units_and_raw_vs_built_axis_identity():
    batch = _batch()
    assert batch.reporting_currency == "USD"
    assert batch.measure == "P"
    assert batch.factor_keys == (NODE.key, RAW.key, SPOT.key)
    assert batch.risk_axis.keys == batch.factor_keys
    assert [axis.source_space for axis in batch.axes] == ["built_node", "raw_quote", "raw_quote"]
    assert [axis.shift_unit for axis in batch.axes] == ["decimal_rate", "relative_fraction", "relative_fraction"]
    # Rate shifts are not implicitly converted from bp and relative shocks
    # include the actual sign of a negative-rate starting point.
    np.testing.assert_allclose(batch.scenario_value_matrix(), (
        (.0401, -.022, 1.05), (.0398, -.016, 1.35), (.04, -.02, 1.25)
    ), rtol=0, atol=3e-16)
    for i in range(3):
        assert tuple(batch.scenario_values(i)) == batch.factor_keys
        assert tuple(batch.scenario_values(i).values()) == tuple(batch.scenario_value_matrix()[i])
    np.testing.assert_allclose(batch.normalized_weights, [0.3, 0.7, 0.0], atol=1e-15)
    np.testing.assert_array_equal(batch.scenario_value_matrix([2, 0]), batch.scenario_value_matrix()[[2, 0]])
    assert batch.scenario_value_matrix([]).shape == (0, 3)


def test_batch_takes_immutable_owned_snapshots_and_ordered_digest():
    ids, axes = list(_batch().scenario_ids), list(_batch().axes)
    shocks = _batch().shocks.copy()
    weights = np.array([3., 7., 0.])
    base = dict(_batch().base_values)
    batch = _batch(scenario_ids=ids, axes=axes, shocks=shocks, weights=weights, base_values=base)
    original_digest = batch.digest
    assert original_digest == _batch().digest
    ids[0] = "mutated"
    axes.reverse()
    shocks[0, 0] = .999
    weights[0] = 90.
    base[NODE.key] = 99.
    assert batch.digest == original_digest
    np.testing.assert_array_equal(batch.shocks, _batch().shocks)
    np.testing.assert_array_equal(batch.weights, _batch().weights)
    assert batch.scenario_ids == _batch().scenario_ids
    assert dict(batch.base_values) == dict(_batch().base_values)
    for array in (batch.base_array, batch.shocks, batch.weights,
                  batch.normalized_weights, batch.scenario_value_matrix()):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    with pytest.raises(TypeError):
        batch.base_values[NODE.key] = .01
    with pytest.raises(TypeError):
        batch.scenario_values(0)[NODE.key] = .01

    permutation = [2, 0, 1]
    other = _batch(
        axes=tuple(batch.axes[i] for i in permutation), shocks=batch.shocks[:, permutation],
    )
    assert other.digest != batch.digest
    assert other.scenario_values(0) == batch.scenario_values(0)
    for changes in ({"base_id": "other"}, {"provenance": "other"}, {"reporting_currency": "EUR"},
                    {"weights": [7., 3., 0.]}, {"scenario_ids": ("gain", "loss", "zero-mass")},
                    {"base_values": {**batch.base_values, NODE.key: .03}}):
        assert _batch(**changes).digest != batch.digest


@pytest.mark.parametrize("updates,pattern", [
    ({"measure": "Q"}, "P measure"),
    ({"measure": "p"}, "P measure"),
    ({"scenario_ids": ("x", "x", "y")}, "unique"),
    ({"scenario_ids": ("x", "", "y")}, "nonempty"),
    ({"scenario_ids": "abc"}, "sequence"),
    ({"base_id": ""}, "base market ID"),
    ({"provenance": " "}, "provenance"),
    ({"reporting_currency": "US"}, "currency"),
    ({"shocks": [[0., 0., 0.]]}, "shape"),
    ({"shocks": np.zeros((3, 3), dtype=bool)}, "real numeric"),
    ({"shocks": np.zeros((3, 3), dtype=complex)}, "real numeric"),
    ({"shocks": np.full((3, 3), "0.1")}, "real numeric"),
    ({"shocks": np.full((3, 3), np.nan)}, "finite"),
    ({"weights": [-1., 0., 2.]}, "nonnegative"),
    ({"weights": [0., 0., 0.]}, "positive"),
    ({"weights": [1., np.inf, 2.]}, "finite"),
    ({"weights": [True, 1., 0.]}, "numeric"),
    ({"weights": [1.]}, "shape"),
    ({"base_values": {NODE.key: .04}}, "exactly"),
    ({"base_values": {RAW.key: -.02, NODE.key: .04, SPOT.key: -1.}}, "strictly positive"),
    ({"base_values": {RAW.key: False, NODE.key: .04, SPOT.key: 1.}}, "finite real"),
    ({"base_values": {RAW.key: -.02, NODE.key: np.nan, SPOT.key: 1.}}, "finite"),
    ({"shocks": [[0., 0., -1.], [0., 0., 0.], [0.,0.,0.]]}, "strictly positive"),
    ({"base_values": {RAW.key: -.02, NODE.key: 1e308, SPOT.key: 1.},
      "shocks": [[1e308, 0., 0.], [0., 0., 0.], [0.,0.,0.]]}, "shifted factor"),
])
def test_malformed_batches_fail_before_pricing(updates, pattern):
    with pytest.raises((ValueError, TypeError), match=pattern):
        _batch(**updates)


def test_physical_axis_duplicates_and_mixed_representation_guard():
    quote_alias = replace(RAW, key=RiskFactorKey("RATES_QUOTE", "other alias"))
    inverse = FxSpotQuote("USD", "GBP", .80, "inverse", ASOF).definition
    built_same_curve = native_zero_node_definition("GBP-OIS", "GBP", date(2027, 1, 4))
    for definitions, pattern in [
        ((RAW, RAW), "unique"),
        ((RAW, quote_alias), "unique"),
        ((SPOT, inverse), "orientations"),
        ((RAW, built_same_curve), "both raw quotes and built nodes"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            _batch(
                axes=tuple(ShockAxis(d, "absolute") for d in definitions),
                shocks=np.zeros((3, 2)), base_values={d.key: 1. for d in definitions},
            )
    with pytest.raises(ValueError, match="physical source type"):
        ShockAxis(replace(NODE, source_key=QuoteKey("wrong")), "absolute")
    with pytest.raises(ValueError, match="physical source type"):
        ShockAxis(replace(RAW, source_key=BuiltNodeKey("wrong")), "absolute")


def test_vol_nonnegative_and_index_selection():
    vol = RiskFactorDefinition(
        RiskFactorKey("OPTIONLET_VOLATILITY", "GBP-SONIA"), "normal_volatility",
        "decimal_rate_per_sqrt_year", "GBP", "optionlet_volatility", QuoteKey("sonia-normal"),
    )
    with pytest.raises(ValueError, match="nonnegative"):
        _batch(axes=(ShockAxis(vol, "absolute"),), shocks=[[-.02], [0.], [.04]], base_values={vol.key: .01})
    batch = _batch()
    for i in (True, False, -1, 3, 1.0):
        with pytest.raises(IndexError):
            batch.scenario_values(i)
    with pytest.raises(ValueError, match="duplicate"):
        batch.scenario_value_matrix([1, 1])


@pytest.mark.filterwarnings("ignore:Setting the dtype on a NumPy array:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
def test_public_shock_arrays_cannot_mutate_stored_dtype_or_shape():
    batch = _batch()
    before_digest = batch.digest
    before_shocks = batch.shocks.copy()
    before_levels = batch.scenario_value_matrix().copy()
    before_weights = batch.weights.copy()
    before_base = batch.base_array.copy()

    # Immutable bytes alone were insufficient: an exposed ndarray's dtype
    # and shape properties remain mutable despite its read-only data flag.
    # Corrupt only the returned metadata view, never the persistent contract.
    for attribute in ("shocks", "weights", "base_array"):
        view = getattr(batch, attribute)
        view.dtype = np.uint64
        view.shape = (1, view.size)
        if isinstance(view.base, np.ndarray):
            view.base.dtype = np.uint64
            view.base.shape = (1, view.base.size)
        fresh = getattr(batch, attribute)
        assert fresh.dtype == np.dtype(np.float64)
        assert fresh is not view

    assert batch.digest == before_digest
    np.testing.assert_array_equal(batch.shocks, before_shocks)
    np.testing.assert_array_equal(batch.weights, before_weights)
    np.testing.assert_array_equal(batch.base_array, before_base)
    np.testing.assert_array_equal(batch.scenario_value_matrix(), before_levels)
    for i in range(len(batch.scenario_ids)):
        assert tuple(batch.scenario_values(i).values()) == tuple(before_levels[i])
    # Constructing a changed batch from fresh views retains their semantics.
    changed = replace(batch, base_id="other-explicit-base")
    assert changed.digest != batch.digest
    np.testing.assert_array_equal(changed.scenario_value_matrix(), before_levels)


@pytest.mark.parametrize("updates", [
    {"shocks": np.ma.array(np.zeros((3,3)), mask=np.eye(3,dtype=bool))},
    {"shocks": np.ma.array(np.zeros((3,3)), mask=False)},
    {"shocks": [[0.,0.,0.], np.ma.array([0.,1.,0.], mask=[0,1,0]), [0.,0.,0.]]},
    {"weights": np.ma.array([3.,7.,0.], mask=[1,0,0])},
    {"weights": np.ma.array([3.,7.,0.], mask=False)},
    {"weights": [3., np.ma.masked, 0.]},
    {"base_values": {RAW.key: -.02, NODE.key: np.ma.masked, SPOT.key: 1.25}},
])
def test_masked_market_values_are_never_unwrapped_as_live_shocks(updates):
    with pytest.raises(ValueError, match="masked"):
        _batch(**updates)


def test_explicit_base_id_cannot_alias_a_scenario_id():
    with pytest.raises(ValueError, match="base IDs must be distinct"):
        _batch(base_id="loss")
