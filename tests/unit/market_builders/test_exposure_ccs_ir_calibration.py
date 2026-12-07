"""Source-selected CCS IR calibration inputs and the generic LGM fitter boundary."""
from __future__ import annotations

from dataclasses import replace
from math import sqrt
from pathlib import Path
from shutil import copyfile
from xml.etree import ElementTree as ET

import QuantLib as ql
import pytest

from ingot.adapters.market_inputs.exposure_ccs_ir_calibration import (
    build_exposure_ccs_ir_calibration_inputs,
)
from ingot.adapters.market_inputs.exposure_ccs_market_types import ExposureCcsMarketError
from ingot.adapters.ore_exposure_market import assemble_exposure_market
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.market_types import ResolvedMarketRole, ResolvedObjectMapping
from ingot.calibration.lgm.swaption import bachelier_price


INPUT = Path("/Users/gordonlee/Documents/Engine/Examples/Exposure/Input")
ORE = INPUT / "ore_ccs.xml"
SHARED = INPUT.parent.parent / "Input"


@pytest.fixture(scope="module")
def ccs_ir_inputs():
    if not ORE.is_file():
        pytest.skip("pinned original CCS raw market source unavailable")
    assembly = assemble_exposure_market(ORE)
    role = resolve_market_roles(ET.fromstring(ORE.read_bytes()),
                                assembly.source_files["marketConfigFile"])["lgmcalibration"]
    market = assembly.ccs_calibration_market
    bound = build_exposure_ccs_ir_calibration_inputs(
        market=market, role=role, source_files=assembly.source_files,
    )
    return assembly, role, market, bound


def test_original_ccs_ir_baskets_bind_all_55_targets_and_selected_curve_roles(ccs_ir_inputs):
    assembly, _role, market, bound = ccs_ir_inputs
    assert bound.target_count == 55
    assert set(bound.baskets) == {"IR:EUR", "IR:USD", "IR:GBP", "IR:CHF", "IR:JPY"}
    assert all(len(basket.instruments) == 11 for basket in bound.baskets.values())
    assert all(basket.source_sha256 == tuple(sorted(market.source_sha256.items()))
               for basket in bound.baskets.values())

    eur = bound.baskets["IR:EUR"]
    assert eur.discount_curve_reference == "Yield/EUR/EUR1D"
    assert set(eur.projection_curve_references) == {
        "Yield/EUR/EUR3M", "Yield/EUR/EUR6M",
    }
    assert len({item.projection_curve_digest for item in eur.instruments}) == 2

    usd = bound.baskets["IR:USD"]
    assert set(usd.projection_curve_references) == {"Yield/USD/USD3M"}
    assert all("selected lognormal surface=" in item.quote.provenance
               for item in usd.instruments)
    for item, source_vol in zip(
        usd.instruments, market.target_surface_volatilities["IR:USD"], strict=True,
    ):
        black_price = item.annuity * ql.blackFormula(
            ql.Option.Call, item.forward, item.quote.strike,
            source_vol * sqrt(item.quote_expiry_time), 1.0, 0.0,
        )
        assert item.target_price == pytest.approx(black_price, abs=2e-12)

    # ORE resolves the configured JPY volatility object to the CHF surface and
    # uses the swap-index bases attached to that selected source object.
    jpy = bound.baskets["IR:JPY"]
    assert jpy.request.surface.object_reference == "SwaptionVolatility/CHF/CHF_SW_N"
    assert jpy.discount_curve_reference == "Yield/CHF/CHF1D"
    assert {item.convention.profile.currency for item in jpy.instruments} == {"CHF"}


def test_original_normal_surface_targets_remain_bachelier_prices(ccs_ir_inputs):
    _assembly, _role, market, bound = ccs_ir_inputs
    eur = bound.baskets["IR:EUR"]
    source_values = market.target_surface_volatilities["IR:EUR"]
    assert all("selected normal surface=" in item.quote.provenance
               for item in eur.instruments)
    for item, source_vol in zip(eur.instruments, source_values, strict=True):
        assert item.target_price == pytest.approx(
            bachelier_price(item.forward, item.quote.strike, source_vol,
                            item.quote_expiry_time, item.annuity, True),
            abs=2e-12,
        )


def test_ccs_ir_requires_the_selected_projection_role_and_unchanged_sources(
    ccs_ir_inputs, tmp_path,
):
    _assembly, role, market, _bound = ccs_ir_inputs
    index_mapping = role.objects["IndexForwardingCurves"]
    values = dict(index_mapping.values)
    source_ids = dict(index_mapping.source_ids)
    values.pop("EUR-EURIBOR-6M")
    source_ids.pop("EUR-EURIBOR-6M")
    changed_mapping = ResolvedObjectMapping(
        index_mapping.object_type, index_mapping.selected_id, values, source_ids,
    )
    objects = dict(role.objects)
    objects["IndexForwardingCurves"] = changed_mapping
    incomplete_role = ResolvedMarketRole(
        role.role, role.requested_configuration, role.selected_configuration, objects,
    )
    with pytest.raises(ExposureCcsMarketError, match="has no role curve"):
        build_exposure_ccs_ir_calibration_inputs(
            market=market, role=incomplete_role,
            source_files=_assembly_source_files(ccs_ir_inputs),
        )

    sources = _assembly_source_files(ccs_ir_inputs)
    market_config_copy = tmp_path / "todaysmarket.xml"
    copyfile(sources["marketConfigFile"], market_config_copy)
    market_config_copy.write_bytes(market_config_copy.read_bytes() + b"\n")
    sources["marketConfigFile"] = market_config_copy
    with pytest.raises(ExposureCcsMarketError, match="source changed: marketConfigFile"):
        build_exposure_ccs_ir_calibration_inputs(
            market=market, role=role, source_files=sources,
        )


def _assembly_source_files(ccs_ir_inputs):
    assembly, _role, market, _bound = ccs_ir_inputs
    assert set(market.source_sha256) <= set(assembly.source_files)
    return dict(assembly.source_files)
