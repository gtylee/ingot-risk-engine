
from tests.fixtures.test_source_roots import NATIVE_ROOT
from collections import Counter
from datetime import date
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
import QuantLib as ql

from ingot.adapters.market_inputs.curvebuilding_raw import (
    CurveBuildingRawError,
    CurveBuildingRawSources,
    build_curvebuilding_raw_curves,
)
from ingot.adapters.market_inputs.exposure_eur import ExposureEurSources, build_exposure_eur_closure


EXAMPLES = NATIVE_ROOT / 'Examples'
SHARED = EXAMPLES / "Input"
RATIO_CONFIG = EXAMPLES / "CurveBuilding" / "Input" / "curveconfig_discountratio.xml"


def _sources(ratio: bool) -> CurveBuildingRawSources:
    return CurveBuildingRawSources(
        RATIO_CONFIG if ratio else SHARED / "curveconfig.xml",
        SHARED / "curveconfig.xml",
        SHARED / "conventions.xml",
        SHARED / "market_20160205.txt",
        fixing_data=SHARED / "fixings_20160205.txt" if ratio else None,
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
    assert dict(closure.source_sha256)["fixingDataFile"] == sha256(
        (SHARED / "fixings_20160205.txt").read_bytes()
    ).hexdigest()
    resettable = tuple(
        p for p in closure.pillars
        if p.curve_id == "EUR-IN-USD" and p.quote_key.startswith("CC_BASIS_SWAP/")
    )
    assert len(resettable) == 11
    assert max(abs(p.residual) for p in resettable) < 1e-10
    assert len(closure.helper_cashflows) == 11
    assert sum(len(group.helper.cashflows) for group in closure.helper_cashflows) == 2_998
    assert all(group.curve_id == "EUR-IN-USD"
               and group.helper_type == "XCCY Resettable Swap"
               and group.base_currency == "USD"
               for group in closure.helper_cashflows)
    assert all(dict(group.fx_rates_to_base) == {"EUR": 1.132337, "USD": 1.0}
               for group in closure.helper_cashflows)
    assert len(closure.rate_helper_cashflows) == 90
    assert Counter(group.helper_type for group in closure.rate_helper_cashflows) == {
        "OIS": 29,
        "Deposit": 9,
        "FRA": 7,
        "Swap": 14,
        "Tenor Basis Swap": 15,
        "FX Forward": 4,
        "XCCY Swap": 12,
    }
    assert sum(len(group.cashflows) for group in closure.rate_helper_cashflows) == 4_715
    assert {group.curve_id for group in closure.rate_helper_cashflows} == {
        "GBP1D", "GBP3M", "GBP6M", "EUR-IN-USD", "GBP-IN-USD",
    }
    domestic_groups = tuple(group for group in closure.rate_helper_cashflows
                            if group.helper_type not in {"FX Forward", "XCCY Swap"})
    assert all(group.base_currency == "GBP"
               and dict(group.fx_rates_to_base) == {"GBP": 1.0}
               for group in domestic_groups)
    xccy_groups = tuple(group for group in closure.rate_helper_cashflows
                        if group.helper_type == "XCCY Swap")
    assert all(group.curve_id == "GBP-IN-USD" and group.base_currency == "USD"
               and dict(group.fx_rates_to_base)["USD"] == 1.0
               and dict(group.fx_rates_to_base)["GBP"] > 1.0
               for group in xccy_groups)
    fx_groups = tuple(group for group in closure.rate_helper_cashflows
                      if group.helper_type == "FX Forward")
    assert all(group.curve_id == "EUR-IN-USD" and group.base_currency == "USD"
               and dict(group.fx_rates_to_base)["USD"] == 1.0
               for group in fx_groups)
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


def test_semantically_identical_recipe_bytes_change_only_provenance(tmp_path):
    _require_sources()
    original = _sources(ratio=True)
    baseline = build_curvebuilding_raw_curves(original)
    altered = tmp_path / "curveconfig.xml"
    altered.write_bytes(original.curve_config.read_bytes() + b"\n")
    sources = CurveBuildingRawSources(
        altered, original.shared_curve_config, original.conventions,
        original.market_data, original.asof, original.fixing_data,
    )
    result = build_curvebuilding_raw_curves(sources)
    assert result.curve_nodes == baseline.curve_nodes
    assert result.pillars == baseline.pillars
    assert dict(result.source_sha256)["curveConfigFile"] != dict(baseline.source_sha256)["curveConfigFile"]


def test_changed_basis_quote_fails_closed_at_pinned_prerequisite_curve_boundary(tmp_path):
    _require_sources()
    source = _sources(ratio=True)
    changed_market = tmp_path / "market.txt"
    target = "CC_BASIS_SWAP/BASIS_SPREAD/USD/3M/EUR/3M/5Y"
    rows = source.market_data.read_text().splitlines()
    for index, row in enumerate(rows):
        fields = row.split()
        if len(fields) == 3 and fields[1] == target:
            fields[2] = str(float(fields[2]) + 0.0001)
            rows[index] = " ".join(fields)
            break
    else:
        pytest.fail(f"raw market quote {target} not found")
    changed_market.write_text("\n".join(rows) + "\n")
    with pytest.raises(CurveBuildingRawError, match="market differs from pinned Exposure source"):
        build_curvebuilding_raw_curves(CurveBuildingRawSources(
            source.curve_config, source.shared_curve_config, source.conventions,
            changed_market, source.asof, source.fixing_data,
        ))


def test_unsupported_cross_currency_convention_and_fx_forward_role_fail_closed(tmp_path):
    _require_sources()
    source = _sources(ratio=True)
    conventions_root = ET.fromstring(source.conventions.read_bytes())
    convention = next(
        node for node in conventions_root.iter()
        if node.findtext("Id") == "EUR-USD-XCCY-BASIS-CONVENTIONS"
    )
    convention.find("SettlementDays").text = "3"
    altered_conventions = tmp_path / "conventions.xml"
    altered_conventions.write_bytes(ET.tostring(conventions_root))
    with pytest.raises(CurveBuildingRawError, match="EUR-USD-XCCY-BASIS-CONVENTIONS convention changed"):
        build_curvebuilding_raw_curves(CurveBuildingRawSources(
            source.curve_config, source.shared_curve_config, altered_conventions,
            source.market_data, source.asof, source.fixing_data,
        ))

    curve_root = ET.fromstring(source.curve_config.read_bytes())
    eur_curve = next(
        node for node in curve_root.iter("YieldCurve")
        if node.findtext("CurveId") == "EUR-IN-USD"
    )
    fx_forward = next(
        node for node in eur_curve.findall("./Segments/CrossCurrency")
        if node.findtext("Type") == "FX Forward"
    )
    ET.SubElement(fx_forward, "FxForwardCurveDomestic").text = "EUR-FX-FORWARD"
    altered_curve_config = tmp_path / "curveconfig_with_fx_forward_role.xml"
    altered_curve_config.write_bytes(ET.tostring(curve_root))
    with pytest.raises(CurveBuildingRawError, match="FX Forward segment has unsupported fields"):
        build_curvebuilding_raw_curves(CurveBuildingRawSources(
            altered_curve_config, source.shared_curve_config, source.conventions,
            source.market_data, source.asof, source.fixing_data,
        ))


def test_resettable_curve_requires_valid_source_fixing_history(tmp_path):
    _require_sources()
    source = _sources(ratio=True)
    missing = CurveBuildingRawSources(
        source.curve_config, source.shared_curve_config, source.conventions,
        source.market_data, source.asof,
    )
    with pytest.raises(CurveBuildingRawError, match="requires raw fixingDataFile"):
        build_curvebuilding_raw_curves(missing)

    altered = tmp_path / "fixings_20160205.txt"
    altered.write_bytes((SHARED / "fixings_20160205.txt").read_bytes() + b"\n")
    changed = CurveBuildingRawSources(
        source.curve_config, source.shared_curve_config, source.conventions,
        source.market_data, source.asof, altered,
    )
    baseline = build_curvebuilding_raw_curves(source)
    result = build_curvebuilding_raw_curves(changed)
    assert result.curve_nodes == baseline.curve_nodes
    assert dict(result.source_sha256)["fixingDataFile"] != dict(baseline.source_sha256)["fixingDataFile"]

    future = tmp_path / "future_fixings.txt"
    future.write_bytes(altered.read_bytes() + b"2016-02-08 EUR-EURIBOR-3M 0.01\n")
    invalid = CurveBuildingRawSources(
        source.curve_config, source.shared_curve_config, source.conventions,
        source.market_data, source.asof, future,
    )
    with pytest.raises(CurveBuildingRawError, match="invalid, duplicate, or future raw fixing"):
        build_curvebuilding_raw_curves(invalid)
