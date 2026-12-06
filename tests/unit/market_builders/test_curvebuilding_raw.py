from collections import Counter
from datetime import date
from pathlib import Path

import pytest
import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw import (
    CurveBuildingRawError,
    CurveBuildingRawSources,
    build_curvebuilding_raw_curves,
)
from ingot.adapters.market_inputs.exposure_eur import ExposureEurSources, build_exposure_eur_closure


EXAMPLES = Path("/private/tmp/engine-ore-diag-bf4232/Examples")
SHARED = EXAMPLES / "Input"
RATIO_CONFIG = EXAMPLES / "CurveBuilding" / "Input" / "curveconfig_discountratio.xml"


def _sources(ratio: bool) -> CurveBuildingRawSources:
    return CurveBuildingRawSources(
        RATIO_CONFIG if ratio else SHARED / "curveconfig.xml",
        SHARED / "curveconfig.xml",
        SHARED / "conventions.xml",
        SHARED / "market_20160205.txt",
    )


def _require_sources():
    if not SHARED.is_dir() or not RATIO_CONFIG.is_file():
        pytest.skip("pinned raw ORE source checkout is unavailable")


def test_discount_ratio_curves_reprice_raw_quotes_and_combine_exactly():
    _require_sources()
    closure = build_curvebuilding_raw_curves(_sources(ratio=True))
    assert closure.recipe == "discount-ratio"
    curves = closure.curves
    assert set(curves) == {
        "GBP1D",
        "GBP3M",
        "GBP6M",
        "EUR-IN-USD",
        "GBP-IN-USD",
        "GBP-IN-EUR",
    }
    assert Counter(pillar.curve_id for pillar in closure.pillars) == {
        "GBP1D": 29,
        "GBP3M": 19,
        "GBP6M": 26,
        "EUR-IN-USD": 15,
        "GBP-IN-USD": 12,
    }
    assert closure.max_abs_residual < 1e-8
    assert all(abs(p.implied_quote - p.quote) < 1e-8 for p in closure.pillars)
    assert closure.asof == date(2016, 2, 5)
    assert dict(closure.source_sha256)["curveConfigFile"]
    eur = build_exposure_eur_closure(
        ExposureEurSources(
            SHARED / "curveconfig.xml",
            SHARED / "conventions.xml",
            SHARED / "market_20160205.txt",
        )
    )
    sample_dates = (
        ql.Date(5, ql.February, 2016),
        ql.Date(5, ql.February, 2026),
        ql.Date(5, ql.February, 2036),
    )
    for sampled in sample_dates:
        expected = (
            eur.eur1d.discount(sampled, True)
            * curves["GBP-IN-USD"].discount(sampled, True)
            / curves["EUR-IN-USD"].discount(sampled, True)
        )
        assert curves["GBP-IN-EUR"].discount(sampled, True) == pytest.approx(expected, abs=1e-12)


def test_consistency_curves_reprice_gbp_chf_and_jpy_quotes():
    _require_sources()
    closure = build_curvebuilding_raw_curves(_sources(ratio=False))
    assert closure.recipe == "consistency-ois"
    assert set(closure.curves) == {
        "GBP1D",
        "GBP3M",
        "GBP6M",
        "CHF1D",
        "CHF3M",
        "CHF6M",
        "JPY1D",
        "JPY6M",
    }
    assert Counter(pillar.curve_id for pillar in closure.pillars) == {
        "GBP1D": 29,
        "GBP3M": 19,
        "GBP6M": 26,
        "CHF1D": 29,
        "CHF3M": 14,
        "CHF6M": 27,
        "JPY1D": 20,
        "JPY6M": 18,
    }
    assert closure.max_abs_residual < 1e-8
    assert all(abs(p.implied_quote - p.quote) < 1e-8 for p in closure.pillars)
    for curve in closure.curves.values():
        assert curve.referenceDate() == ql.Date(5, ql.February, 2016)
        assert curve.discount(ql.Date(5, ql.February, 2036), True) > 0


def test_raw_curve_builder_rejects_modified_market_sources(tmp_path):
    _require_sources()
    altered = tmp_path / "conventions.xml"
    altered.write_bytes((SHARED / "conventions.xml").read_bytes() + b"\n")
    sources = CurveBuildingRawSources(
        SHARED / "curveconfig.xml",
        SHARED / "curveconfig.xml",
        altered,
        SHARED / "market_20160205.txt",
    )
    with pytest.raises(CurveBuildingRawError, match="conventionsFile differs from pinned"):
        build_curvebuilding_raw_curves(sources)
