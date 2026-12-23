from dataclasses import replace
from datetime import date
from hashlib import sha256
from types import SimpleNamespace

import pytest

from ingot.adapters.market_inputs import inventory_sources
from ingot.adapters.market_inputs.inventory_sources import InventorySources
from ingot.adapters.market_inputs.ore_market_csv import read_ore_market_quotes
from ingot.adapters.risk_inputs.ore_cross_currency_dependencies import load_quote_values
from ingot.domain import RunRequest, ValuationContext
from ingot.market_types import CurveQuoteSpec, ResolvedMarketRole
from ingot.sensitivity.types import UnsupportedSensitivityError


def test_request_source_shares_quote_parse_not_selection_or_tree(tmp_path, monkeypatch):
    path = tmp_path / "market.txt"
    path.write_text(
        "# comment\n20240228,A,1\n2024-02-28;A;2\n"
        "20240229 B 3\n20240229 A 4\n20240228 D 5\n",
        encoding="utf-8",
    )
    config = tmp_path / "config.xml"
    config.write_text("<Root><Field>base</Field></Root>", encoding="utf-8")
    prepare = InventorySources()
    original, passes = inventory_sources._ore_quote_records, []

    def records(source, text):
        passes.append(source)
        yield from original(source, text)

    monkeypatch.setattr(inventory_sources, "_ore_quote_records", records)
    for day, selected in ((28, {"A", "D"}), (29, {"B"}), (29, {"A", "B"})):
        asof = date(2024, 2, day)
        expected = read_ore_market_quotes(path, asof, selected)
        actual = prepare.market_quotes(path, asof, selected)
        assert actual == expected
        actual[0].clear()
    assert passes == [path]
    one = prepare.xml(config, "curve config")
    one.find("Field").text = "local edit"
    assert prepare.xml(config, "curve config").findtext("Field") == "base"
    prepare.require_current()
    config.write_text("<Root><Field>new file</Field></Root>", encoding="utf-8")
    with pytest.raises(UnsupportedSensitivityError, match="configured inventory source changed"):
        prepare.require_current()
    assert InventorySources().xml(config, "curve config").findtext("Field") == "new file"


@pytest.fixture
def strict_request(tmp_path):
    path = tmp_path / "market.txt"
    path.write_text(
        "# comment\n20240228 A 1 # inline comment for strict parser only\n"
        "20240228 B nan\n20240229 A 3\n20240229 B 4\n"
        "20240229 D 1\n20240229 D 2\n",
        encoding="utf-8",
    )
    config = tmp_path / "config.xml"
    config.write_text("<Root/>", encoding="utf-8")
    fixing = tmp_path / "fixings.txt"
    fixing.write_text("20240228 AUD-BBSW-3M 0.043\n", encoding="utf-8")
    return RunRequest(
        ValuationContext(date(2024, 2, 29), "AUD"), (), tmp_path, tmp_path,
        path, fixing, config, config, config, "discount", {},
    )


def test_strict_inventory_stays_date_role_optional_and_fixing_source_bound(strict_request):
    role = ResolvedMarketRole("pricing", "discount", "default", {})
    alternate_role = ResolvedMarketRole("sensitivity", "usd", "usd", {})
    specs = {"specific": SimpleNamespace(
        quote_specs=(CurveQuoteSpec("OPTIONAL", "3M", True, "Deposit", "AUD"),),
        index_overrides={},
    )}
    sources = InventorySources()
    first = load_quote_values(strict_request, {"A", "B", "OPTIONAL"}, {"AUD": "first"}, role, specs,
                              sources=sources)
    older = replace(strict_request, context=ValuationContext(date(2024, 2, 28), "AUD"),
                    fixing_data_file=None)
    second = load_quote_values(older, {"A"}, {"AUD": "second"}, alternate_role, specs,
                               sources=sources)
    assert first.quote_values == {"A": 3, "B": 4}
    assert second.quote_values == {"A": 1}
    assert first.selected_market_role == role
    assert second.selected_market_role == alternate_role
    assert second.currency_discount_curves == {"AUD": "second"}
    assert first.source_sha256["fixing_data_file"] == sha256(strict_request.fixing_data_file.read_bytes()).hexdigest()
    assert "fixing_data_file" not in second.source_sha256
    assert first.source_sha256["market_data_file"] == second.source_sha256["market_data_file"]
    assert len(sources._records) == 1
    for request, key, diagnostic in ((strict_request, "D", "duplicated"), (older, "B", "non-finite"),
                                     (strict_request, "MISSING", "missing")):
        with pytest.raises(UnsupportedSensitivityError, match=diagnostic):
            load_quote_values(request, {key}, {}, role, specs, sources=sources)
    with pytest.raises(ValueError, match="expects 3 fields"):
        sources.market_quotes(strict_request.market_data_file, strict_request.context.asof, {"A"})
    sources.require_current()


def test_shared_strict_parser_rejects_malformed_unselected_record(strict_request):
    with strict_request.market_data_file.open("a", encoding="utf-8") as stream:
        stream.write("20240230 UNSELECTED 1\n")
    with pytest.raises(UnsupportedSensitivityError, match="invalid selected market quote on line 8"):
        load_quote_values(strict_request, {"A"}, {}, None, {}, sources=InventorySources())
