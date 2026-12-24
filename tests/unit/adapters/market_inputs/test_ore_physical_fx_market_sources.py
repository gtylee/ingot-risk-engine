from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from ingot.adapters.market_inputs.ore_physical_fx_market import build_eur_usd_physical_market
from ingot.domain import FXForward, RunRequest, ValuationContext
from ingot.domain.source_manifest import MarketDataFileManifest
from ingot.errors import UnsupportedInputError


def _physical_request(tmp_path: Path, *, multiple_sources: bool) -> RunRequest:
    first = tmp_path / "market-first.txt"
    first.write_text("first source\n", encoding="utf-8")
    paths = [first]
    if multiple_sources:
        later = tmp_path / "market-later.txt"
        later.write_text("later source\n", encoding="utf-8")
        paths.append(later)
    manifest = MarketDataFileManifest(
        tuple(path.resolve() for path in paths),
        tuple(sha256(path.read_bytes()).hexdigest() for path in paths),
    )
    return RunRequest(
        context=ValuationContext(date(2019, 12, 30), "EUR"),
        portfolio=(FXForward(
            "FX_EUR_USD", "CPTY", "CPTY", date(2029, 3, 1), "EUR", 1_000_000,
            "USD", 1_100_000, "Physical"),),
        input_dir=tmp_path,
        output_dir=tmp_path / "Output",
        market_data_file=paths[0],
        fixing_data_file=None,
        curve_config_file=tmp_path / "curveconfig.xml",
        conventions_file=tmp_path / "conventions.xml",
        market_config_file=tmp_path / "todaysmarket.xml",
        market_configuration="default",
        reports={"npv": "npv.csv"},
        source_files={"marketDataFile": paths[0]},
        market_data_sources=manifest if multiple_sources else None,
    )


@pytest.mark.parametrize("usd_reference", ["Yield/USD/USD-IN-EUR", "Yield/USD/USD1D"])
def test_multi_file_guard_is_scoped_to_selected_physical_usd_market(tmp_path, monkeypatch, usd_reference):
    request = _physical_request(tmp_path, multiple_sources=True)
    role = SimpleNamespace(objects={"DiscountingCurves": SimpleNamespace(values={"USD": usd_reference})})
    monkeypatch.setattr(
        "ingot.adapters.market_inputs.ore_physical_fx_market._selected_mappings",
        lambda _request: (role, {}, {}, {}),
    )
    if usd_reference == "Yield/USD/USD-IN-EUR":
        with pytest.raises(
            UnsupportedInputError,
            match="ordered multi-file marketDataFile is not supported for the USD-IN-EUR physical market",
        ):
            build_eur_usd_physical_market(request)
    else:
        assert build_eur_usd_physical_market(request) is None

