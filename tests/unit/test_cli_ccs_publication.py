"""Cross-currency original CLI routing and binary publication contracts."""
import gzip
import json

from ingot.adapters.original_cli_reports import (
    OriginalCliReportBundle, publish_original_cli_reports, select_original_cli_capability,
)


def test_mixed_currency_swap_route_requires_active_simulation_and_xva(tmp_path):
    portfolio = tmp_path / "book.xml"
    portfolio.write_text(
        "<Portfolio><Trade id='T'><TradeType>Swap</TradeType><SwapData>"
        "<LegData><Currency>GBP</Currency></LegData>"
        "<LegData><Currency>JPY</Currency></LegData>"
        "</SwapData></Trade></Portfolio>")
    source = tmp_path / "run.xml"
    source.write_text(
        "<ORE><Setup><Parameter name='inputPath'>.</Parameter>"
        "<Parameter name='portfolioFile'>book.xml</Parameter></Setup>"
        "<Analytics>" + "".join(f"<Analytic type='{name}'><Parameter name='active'>Y</Parameter>"
                                "</Analytic>" for name in ("npv", "simulation", "xva"))
        + "</Analytics></ORE>")
    assert select_original_cli_capability(source) == "exposure_ccs_original"
    portfolio.write_text(portfolio.read_text().replace("JPY", "GBP"))
    assert select_original_cli_capability(source) is None


def test_original_publication_preserves_binary_and_text_with_incomplete_manifest(tmp_path):
    source = tmp_path / "run.xml"
    data = gzip.compress(b"test simulation payload")
    bundle = OriginalCliReportBundle(
        "simulation", source, "0" * 64, ("simulation", "curves"),
        {"cube.csv.gz": data, "npv.csv": "NPV\n1\n"}, False, "bounded test",
        ({"name": "curves", "status": "UNSUPPORTED"},))
    output = tmp_path / "output"
    result = publish_original_cli_reports(bundle, output)
    assert result["ordinary_request_complete"] is False
    assert (output / "cube.csv.gz").read_bytes() == data
    assert (output / "npv.csv").read_text() == "NPV\n1\n"
    manifest = json.loads((output / "ingot_original_report_manifest.json").read_text())
    assert manifest["computed_report_files"] == ["cube.csv.gz", "npv.csv"]
    assert manifest["artifacts"][0]["status"] == "UNSUPPORTED"
