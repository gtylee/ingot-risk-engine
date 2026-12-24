from datetime import date
from types import SimpleNamespace as S

import pytest
import QuantLib as ql

from ingot.adapters.report_inputs import market_risk_ordinary_curves as curves_module


ASOF = date(2016, 2, 5)
LAST = date(2066, 2, 9)
OUTSIDE = date(2067, 2, 7)


def _pricing_for_curve(tmp_path, monkeypatch, curve):
    source = tmp_path / "ore.xml"
    source.write_text("<ORE/>")
    market_config = tmp_path / "market.xml"
    market_config.write_text("<TodaysMarket/>")
    source_hashes = {"ore.xml": "a" * 64}
    scope = S(entrypoint=source, request=S(market_config_file=market_config))
    in_range_curve = ql.FlatForward(ql.Date(5, 2, 2016), .01, ql.Actual365Fixed())
    in_range_curve.enableExtrapolation()
    pricing = S(scope=scope, source_sha256=source_hashes,
                result=S(context=S(asof=ASOF)),
                pricing_market=S(
                    provenance={"discount:EUR": {
                        "market_role": "pricing", "selected_configuration": "default",
                        "curve_id": "EUR1D"}, "forward:EUR-EURIBOR-6M": {
                        "market_role": "pricing", "selected_configuration": "default",
                        "curve_id": "EUR6M"}},
                    discount_curves={"EUR": in_range_curve},
                    forwarding_curves={"EUR-EURIBOR-6M": curve}),
                )
    analytic = S(parameters={"active": "Y", "configuration": "default",
                             "grid": "2,1Y", "outputFileName": "curves.csv",
                             "outputTodaysMarketCalibration": "N"})
    monkeypatch.setattr(curves_module, "read_ore_report_request",
                        lambda _root: S(active_by_name={"curves": analytic}))
    monkeypatch.setattr(curves_module, "market_risk_source_sha256",
                        lambda _scope: source_hashes)
    monkeypatch.setattr(curves_module, "_selected_columns",
                        lambda *_args, **_kwargs: (
                            ("discount", "EUR", "Yield/EUR/EUR1D"),
                            ("index", "EUR-EURIBOR-6M", "Yield/EUR/EUR6M")))
    monkeypatch.setattr(curves_module, "_grid", lambda *_args: (
        ("1Y", LAST), ("51Y", OUTSIDE)))
    monkeypatch.setattr(curves_module, "build_ordinary_curve_source_dependencies",
                        lambda *_args: S(curves={}, quote_sha256={}, blockers={}))
    return source, pricing


def _zero_curve(*, extrapolate=False):
    dates = (ql.Date(5, 2, 2016), ql.Date(9, 2, 2066))
    curve = ql.ZeroCurve(dates, (.02, .03), ql.Actual365Fixed(), ql.TARGET())
    if extrapolate:
        curve.enableExtrapolation()
    return curve


def test_requested_curve_grid_respects_each_curves_extrapolation_policy(
        tmp_path, monkeypatch):
    bounded = _zero_curve()
    ql_outside = ql.Date(7, 2, 2067)
    ql_inside = ql.Date(9, 2, 2066)
    assert bounded.maxDate() == ql_inside
    assert not bounded.allowsExtrapolation()
    # Forced extrapolation creates a plausible number, while the default
    # QuantLib policy correctly rejects the same requested report date.
    assert bounded.discount(ql_outside, True) == pytest.approx(0.21412869157809933, abs=1e-14)
    with pytest.raises(RuntimeError):
        bounded.discount(ql_outside)
    in_range_value = bounded.discount(ql_inside)

    source, pricing = _pricing_for_curve(tmp_path, monkeypatch, bounded)
    report = curves_module.build_market_risk_ordinary_curves_report(source, pricing)
    assert report is not None
    assert not report.full_report
    assert report.supported_columns == ("EUR",)
    assert report.coverage_row_count == 2
    assert report.unsupported_columns == ("EUR-EURIBOR-6M",)
    assert "curves.csv" not in report.files
    assert "curves_supported.csv" in report.files
    coverage_lines = report.files["curves_coverage.csv"].splitlines()
    supported_lines = report.files["curves_supported.csv"].splitlines()
    assert len(coverage_lines) - 1 == report.coverage_row_count
    assert len(supported_lines) - 1 == report.grid_rows == 2
    assert "requested grid date 2067-02-07" in report.blockers[0]

    bounded.enableExtrapolation()
    assert bounded.allowsExtrapolation()
    assert bounded.discount(ql_inside) == in_range_value
    extrapolated_source, extrapolated_pricing = _pricing_for_curve(
        tmp_path, monkeypatch, bounded)
    enabled_report = curves_module.build_market_risk_ordinary_curves_report(
        extrapolated_source, extrapolated_pricing)
    assert enabled_report is not None and enabled_report.full_report
    assert enabled_report.coverage_row_count == 2
    assert enabled_report.unsupported_columns == ()
    assert "curves.csv" in enabled_report.files
    assert enabled_report.supported_columns == ("EUR", "EUR-EURIBOR-6M")
