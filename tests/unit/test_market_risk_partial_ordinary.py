"""Partial ordinary reports never impersonate the requested complete book."""
from types import SimpleNamespace as S

import pytest

from ingot.adapters.report_inputs import market_risk_cli as cli


@pytest.mark.parametrize(("selected", "blocked"), [
    (("swap", "fx"), ("unsupported",)),
    (("renamed-fx", "renamed-swap"), ("unsupported-2", "unsupported-1")),
])
def test_supported_trade_rows_survive_unsupported_neighbours(
        monkeypatch, tmp_path, selected, blocked):
    source = tmp_path / "request.xml"
    source.write_text("<ORE/>")
    requests = {kind: S(output_file=lambda default: default,
                        parameter=lambda name, default: default)
                for kind in ("npv", "cashflow")}
    monkeypatch.setattr(cli, "read_ore_report_request",
                       lambda _root: S(active_by_name=requests, by_name=requests))
    book = (*blocked[:1], *selected, *blocked[1:])
    monkeypatch.setattr(cli, "audit_market_risk_entrypoint", lambda _source: S(
        portfolio_trade_types=tuple((trade_id, "fixture") for trade_id in book)))
    monkeypatch.setattr(cli, "build_market_risk_rates_fx_scope", lambda *_a, **_k: S(
        selected_trade_ids=selected,
        excluded_trades=tuple((t, "unsupported fixture terms") for t in blocked)))
    monkeypatch.setattr(cli, "price_market_risk_ordinary_scope", lambda *_a, **_k: S(
        evaluated_fx_forwards=(), result=S(
            trades=selected, valuations=selected, cashflows=selected)))
    monkeypatch.setattr(cli, "render_pricing_result_npv_csv",
                       lambda result: "\n".join(result.valuations))
    monkeypatch.setattr(cli, "render_pricing_result_cashflow_csv",
                       lambda result, **_kwargs: "\n".join(result.cashflows))
    reports, complete, coverage = cli._merge_ordinary_pricing_reports(
        source, {"risk.csv": "unchanged", "npv_supported.csv": "reserved"}, True, ())
    assert not complete
    assert reports == {"risk.csv": "unchanged", "npv_supported.csv": "reserved",
                       "flows_supported.csv": "\n".join(selected)}
    status = {row["name"]: row for row in coverage}
    assert status["analytic:cashflow"]["status"] == "PARTIAL"
    assert status["analytic:npv"]["status"] == "DEFERRED"
    for trade in selected:
        assert status[f"ordinary_trade:cashflow/{trade}"]["status"] == "COMPUTED"
    for trade in blocked:
        assert status[f"ordinary_trade:cashflow/{trade}"]["blockers"] == (
            "unsupported fixture terms",)


def test_market_requirements_bind_only_selected_source_trades(tmp_path):
    from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
    from ingot.adapters.ore_exposure_requirements import portfolio_market_requirements

    source = tmp_path / "portfolio.xml"
    ccs = ('<Trade id="alias"><TradeType>Swap</TradeType><SwapData>'
           '<LegData><Currency>EUR</Currency><Index>EUR-EURIBOR-6M</Index></LegData>'
           '<LegData><Currency>USD</Currency><Index>USD-LIBOR-3M</Index></LegData>'
           '</SwapData></Trade>')
    other = '<Trade id="neighbor"><TradeType>Unsupported</TradeType></Trade>'
    for rows in ((ccs, other), (other, ccs)):
        source.write_text(f"<Portfolio>{''.join(rows)}</Portfolio>")
        scoped = portfolio_market_requirements(source, "EUR", trade_ids=("alias",))
        assert scoped.currencies == {"EUR", "USD"}
        assert scoped.indexes == {"EUR-EURIBOR-6M", "USD-LIBOR-3M"}
        assert scoped.pairs == {"EURUSD"}
        with pytest.raises(ExposureMarketAssemblyError, match="unsupported market product"):
            portfolio_market_requirements(source, "EUR")
        with pytest.raises(ExposureMarketAssemblyError, match="missing from"):
            portfolio_market_requirements(source, "EUR", trade_ids=("absent",))


def test_ordinary_partition_requires_identical_csv_schema():
    assert cli._append_ordinary_partition("#TradeId,Value\na,1\n",
        "#TradeId,Value\nb,1.00000000\n") == "#TradeId,Value\na,1\nb,1.00000000\n"
    with pytest.raises(ValueError, match="schemas differ"):
        cli._append_ordinary_partition("#TradeId,Value\na,1\n", "#TradeId,Other\nb,2\n")


def test_capfloors_use_original_ids_without_admitting_unrelated_types(tmp_path, monkeypatch):
    from ingot.adapters.report_inputs import market_risk_ordinary_partitions as partitions

    source = tmp_path / "request.xml"
    calls = []
    def price(request, *, trade_ids):
        calls.append((request, trade_ids))
        return S(npv_rows=("cap", "floor"), cashflow_rows=("cap-flow", "floor-flow"))
    monkeypatch.setattr(partitions, "price_market_risk_ordinary_capfloors", price)
    audit = S(portfolio_trade_types=(("rename-1", "CapFloor"), ("neighbor", "UnsupportedOption"),
                                     ("rename-2", "CapFloor")))
    excluded = {trade_id: "independent partition" for trade_id, _ in audit.portfolio_trade_types}
    assert partitions.price_ordinary_partitions(source, None, None, audit, excluded) == (
        ["cap", "floor"], ["cap-flow", "floor-flow"])
    assert calls == [(source, ("rename-1", "rename-2"))]


def test_curve_scope_is_independent_of_partial_trade_npv_and_cashflows(monkeypatch, tmp_path):
    source = tmp_path / "request.xml"
    source.write_text("<ORE/>")
    requests = {kind: S(output_file=lambda default: default,
                        parameter=lambda name, default: default)
                for kind in ("npv", "cashflow", "curves")}
    monkeypatch.setattr(cli, "read_ore_report_request",
                       lambda _root: S(active_by_name=requests, by_name=requests))
    monkeypatch.setattr(cli, "audit_market_risk_entrypoint", lambda _source: S(
        portfolio_trade_types=(("a", "Swap"), ("b", "Other"))))
    monkeypatch.setattr(cli, "build_market_risk_rates_fx_scope", lambda *_a, **_k: S(
        selected_trade_ids=("a",), excluded_trades=(("b", "other adapter"),)))
    monkeypatch.setattr(cli, "price_market_risk_ordinary_scope", lambda *_a, **_k:
                        S(evaluated_fx_forwards=(), result=S(
                            trades=(), valuations=("a",), cashflows=("a",))))
    monkeypatch.setattr(cli, "price_ordinary_partitions", lambda *_a:
                        ((S(trade_id="b"),), ()))
    monkeypatch.setattr(cli, "render_pricing_result_npv_csv",
                       lambda _r: "#TradeId,NPV\na,1\n")
    monkeypatch.setattr(cli, "render_ore_npv_report",
                       lambda _r, **_k: "#TradeId,NPV\nb,2\n")
    monkeypatch.setattr(cli, "render_pricing_result_cashflow_csv",
                       lambda _r, **_k: "#TradeId,PV\na,1\n")
    monkeypatch.setattr(cli, "build_market_risk_ordinary_curves_report", lambda *_a:
                        S(files={"curves.csv": "#Tenor,Date,EUR\n1M,2016-03-07,1.0\n"},
                          full_report=True, grid_rows=1, supported_columns=("EUR",),
                          unsupported_columns=()))

    reports, complete, coverage = cli._merge_ordinary_pricing_reports(source, {}, True, ())
    assert not complete
    assert set(reports) == {"npv.csv", "flows_supported.csv", "curves.csv"}
    assert reports["npv.csv"] == "#TradeId,NPV\na,1\nb,2\n"
    status = {row["name"]: row["status"] for row in coverage}
    assert status["analytic:npv"] == "COMPLETE"
    assert status["analytic:cashflow"] == "PARTIAL"
    assert status["analytic:curves"] == "COMPLETE"

    monkeypatch.setattr(cli, "price_ordinary_partitions", lambda *_a:
                        ((S(trade_id="a"), S(trade_id="b")), ()))
    with pytest.raises(ValueError, match="disjoint source trades"):
        cli._merge_ordinary_pricing_reports(source, {}, True, ())


def test_curves_only_request_builds_selected_market_without_full_trade_scope(monkeypatch, tmp_path):
    source = tmp_path / "request.xml"
    source.write_text("<ORE/>")
    request = S(output_file=lambda default: default,
                parameter=lambda name, default: default)
    monkeypatch.setattr(cli, "read_ore_report_request",
                       lambda _root: S(active_by_name={"curves": request},
                                       by_name={"curves": request}))
    monkeypatch.setattr(cli, "audit_market_risk_entrypoint", lambda _source: S(
        portfolio_trade_types=(("selected", "FxForward"), ("excluded", "Swaption"))))
    monkeypatch.setattr(cli, "build_market_risk_rates_fx_scope", lambda *_a, **_k: S(
        selected_trade_ids=("selected",), excluded_trades=(("excluded", "other product"),)))
    calls = []
    pricing = S(evaluated_fx_forwards=(), result=S(trades=(), valuations=(), cashflows=()))
    monkeypatch.setattr(cli, "price_market_risk_ordinary_scope", lambda *_a, **_k:
                        calls.append("priced") or pricing)
    monkeypatch.setattr(cli, "build_market_risk_ordinary_curves_report", lambda _source, actual:
                        S(files={"curves.csv": "#Tenor,Date,EUR\n1M,2016-03-07,1.0\n"},
                          full_report=True, grid_rows=1, supported_columns=("EUR",),
                          unsupported_columns=()) if actual is pricing else None)

    reports, complete, coverage = cli._merge_ordinary_pricing_reports(source, {}, True, ())
    assert calls == ["priced"]
    assert complete
    assert reports == {"curves.csv": "#Tenor,Date,EUR\n1M,2016-03-07,1.0\n"}
    status = {row["name"]: row["status"] for row in coverage}
    assert status["analytic:curves"] == "COMPLETE"


def test_curves_report_keeps_missing_selected_columns_deferred(monkeypatch, tmp_path):
    source = tmp_path / "request.xml"
    source.write_text("<ORE/>")
    request = S(output_file=lambda default: default,
                parameter=lambda name, default: default)
    monkeypatch.setattr(cli, "read_ore_report_request",
                       lambda _root: S(active_by_name={"curves": request},
                                       by_name={"curves": request}))
    monkeypatch.setattr(cli, "audit_market_risk_entrypoint", lambda _source: S(
        portfolio_trade_types=(("selected", "FxForward"), ("excluded", "Swaption"))))
    monkeypatch.setattr(cli, "build_market_risk_rates_fx_scope", lambda *_a, **_k: S(
        selected_trade_ids=("selected",), excluded_trades=(("excluded", "other product"),)))
    pricing = S(evaluated_fx_forwards=(), result=S(trades=(), valuations=(), cashflows=()))
    monkeypatch.setattr(cli, "price_market_risk_ordinary_scope", lambda *_a, **_k: pricing)
    coverage_csv = "#Curve,Status\n" + "".join(
        f"CURVE_{index},COMPUTED\n" for index in range(24)) + "EUR-EURIBOR-6M,UNSUPPORTED\n"
    supported_csv = "#Tenor,Date,EUR\n" + "".join(
        f"{index}Y,2017-02-05,1.0\n" for index in range(51))
    monkeypatch.setattr(cli, "build_market_risk_ordinary_curves_report", lambda *_a:
                        S(files={"curves_supported.csv": supported_csv,
                                 "curves_coverage.csv": coverage_csv},
                          full_report=False, grid_rows=51, coverage_row_count=25,
                          supported_columns=tuple(f"CURVE_{i}" for i in range(24)),
                          unsupported_columns=("EUR-EURIBOR-6M",)))

    reports, complete, coverage = cli._merge_ordinary_pricing_reports(source, {}, True, ())
    assert not complete
    assert "curves.csv" not in reports
    assert set(reports) == {"curves_supported.csv", "curves_coverage.csv"}
    status = {row["name"]: row for row in coverage}
    assert status["analytic:curves"]["status"] == "DEFERRED"
    assert "computes 24 of 25 requested curve columns" in status["analytic:curves"]["blockers"][0]
    assert status["analytic_output:curves/curves_coverage.csv"]["row_count"] == 25
    assert status["analytic_output:curves/curves_supported.csv"]["row_count"] == 51
    assert len(reports["curves_coverage.csv"].splitlines()) - 1 == 25
    assert len(reports["curves_supported.csv"].splitlines()) - 1 == 51
