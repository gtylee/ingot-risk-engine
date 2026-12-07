from pathlib import Path

import pytest

from ingot.adapters.risk_inputs.market_risk import (audit_market_risk_entrypoint,
                                                    inverse_spot_source_bump)
from ingot.sensitivity.types import UnsupportedSensitivityError


PINNED = Path("/private/tmp/pythonore-fixing-base-20261205/Examples/MarketRisk/Input/ore_sensi.xml")
LOCAL = Path(__file__).resolve().parents[2] / "fixtures/minimal_eur_swap/Input/ore.xml"


def test_unchanged_raw_pricing_entrypoint_has_no_active_sensitivity():
    audit = audit_market_risk_entrypoint(LOCAL)
    assert audit.active_analytics == ("npv", "cashflow")
    assert audit.sensitivity_config is None
    assert "exactly one active sensitivity" in audit.blockers[0]
    with pytest.raises(UnsupportedSensitivityError, match="original MarketRisk request"):
        audit.require_executable()


@pytest.mark.skipif(not PINNED.exists(), reason="pinned PythonORE source checkout unavailable")
def test_pinned_original_market_risk_control_and_inverse_spot_sources():
    audit = audit_market_risk_entrypoint(PINNED)
    assert audit.active_analytics == ("npv", "cashflow", "curves", "sensitivity")
    assert audit.sensitivity_config == PINNED.parent / "sensitivity.xml"
    assert {"CDSVolatilities", "CreditCurves", "BaseCorrelations"} <= set(audit.risk_families)
    assert any("recalibrateModels" in blocker for blocker in audit.blockers)
    assert any("parSensitivity" in blocker for blocker in audit.blockers)
    assert any("keyed source shifts" in blocker for blocker in audit.blockers)
    assert any("par conversion" in blocker for blocker in audit.blockers)
    rates = tuple(row for row in audit.configured_shifts
                  if row.family in {"DiscountCurves", "IndexCurves"})
    fx = tuple(row for row in audit.configured_shifts if row.family == "FxSpots")
    assert len(tuple(row for row in rates if row.family == "DiscountCurves")) == 3
    assert len(tuple(row for row in rates if row.family == "IndexCurves")) == 10
    assert all(len(row.buckets) == 16 and row.has_par_conversion for row in rates)
    assert sum(len(row.keyed_overrides) == 2 for row in rates) == 10
    assert sum(not row.keyed_overrides for row in rates) == 3
    assert all("ShiftSize[IR_FD]:0.001" in row.keyed_overrides
               and "ShiftScheme[IR_FD]:Central" in row.keyed_overrides
               for row in rates if row.keyed_overrides)
    assert all(row.shift_type == "Absolute" and row.shift_size == .0001
               and row.shift_scheme == "Forward" for row in rates)
    assert len(fx) == 2 and all(row.shift_type == "Relative" and row.shift_size == .01
                                and row.shift_scheme == "Forward" for row in fx)
    assert len(audit.portfolio_trade_types) == 24
    assert {"CreditDefaultSwap", "IndexCreditDefaultSwap", "Swaption",
            "EquityOption"} <= set(audit.unsupported_portfolio_trade_types)
    assert {name for name, _ in audit.source_sha256} == {
        "entrypoint", "sensitivity", "portfolio"}
    assert all(len(digest) == 64 for _, digest in audit.source_sha256)
    assert [(s.risk_pair, s.source_quote, s.relationship) for s in audit.spots] == [
        ("USDEUR", "FX/RATE/EUR/USD", "inverse_built_spot"),
        ("GBPEUR", "FX/RATE/EUR/GBP", "inverse_built_spot")]
    assert not any("inverse FX" in blocker for blocker in audit.blockers)
    with pytest.raises(UnsupportedSensitivityError, match="unsupported active analytics"):
        audit.require_executable()

    # Original ShiftType=Relative, ShiftSize=0.01. A 1% USDEUR node rise
    # requires a reciprocal decrease in its EUR/USD raw source quote.
    source = audit.spots[0]
    assert source.source_value == 1.132337
    assert (source.shift_type, source.shift_size, source.shift_scheme) == ("Relative", 0.01, "Forward")
    bump = inverse_spot_source_bump(source)
    assert bump.bumped_source == pytest.approx(1.132337 / 1.01)
    assert (1 / bump.bumped_source) / (1 / bump.base_source) - 1 == pytest.approx(0.01)
    assert bump.bumped_source != pytest.approx(source.source_value * 1.01)
    assert bump.representation == "inverse_built_spot"


def test_inverse_transform_rejects_ordinary_direct_quote_and_invalid_shift():
    from ingot.adapters.risk_inputs.market_risk import SpotSource
    direct = SpotSource("EURUSD", "FX/RATE/EUR/USD", "direct_quote", 1.132337,
                        "Relative", 0.01, "Forward")
    with pytest.raises(UnsupportedSensitivityError, match="inverse FX"):
        inverse_spot_source_bump(direct)
    inverse = SpotSource("USDEUR", "FX/RATE/EUR/USD", "inverse_built_spot", 1.132337,
                         "Relative", -1.0, "Forward")
    with pytest.raises(UnsupportedSensitivityError, match="inverse FX"):
        inverse_spot_source_bump(inverse)
