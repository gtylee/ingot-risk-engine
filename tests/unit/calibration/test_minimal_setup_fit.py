"""Actual MinimalSetup curve/target bundle into scenario-consistent INGOT LGM."""
from datetime import date
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from xml.etree import ElementTree as ET

import pytest

from ingot.calibration.minimal_setup.lgm_fit import fit_minimal_setup_ingot_lgm
from ingot.market.minimal_setup import build_minimal_setup_actual_eur_basket


SOURCE=Path("/Users/gordonlee/Documents/Engine/Examples/MinimalSetup/Input")


@pytest.fixture(scope="module")
def actual():
    if not all((SOURCE/name).is_file() for name in (
            "ore.xml","simulation.xml","todaysmarket.xml","curveconfig.xml",
            "conventions.xml","market_20160205_flat.txt")):
        pytest.skip("pinned original MinimalSetup inputs unavailable")
    return build_minimal_setup_actual_eur_basket(SOURCE,through_date=date(2040,2,5))


@pytest.fixture(scope="module")
def fit(actual):
    return fit_minimal_setup_ingot_lgm(actual,SOURCE,alpha_upper_bound=.1)


def test_actual_eur_basket_fit_and_independent_reprice(fit,actual):
    assert fit.result.success and fit.result.status=="converged"
    assert len(fit.result.alpha_values)==len(actual.basket.instruments)==11
    assert fit.source_alpha_grid==(1.,2.,3.,4.,5.,7.,10.)
    assert fit.initial_alpha==.01
    assert fit.effective_alpha_grid==tuple(i.expiry_time for i in actual.basket.instruments[:-1])
    assert max(abs(x) for x in fit.result.price_residuals)<1e-8
    assert max(abs(x) for x in fit.repricing_residuals)<1e-8
    assert max(fit.result.quadrature_errors)<1e-9
    assert max(fit.result.tail_bounds)<1e-12
    assert fit.result.projection_curve_digest==actual.basket.instruments[0].projection_curve_digest
    with pytest.raises(ValueError,match="proRata floating-spread mapping"):
        fit.require_ore_engine_parity()


def test_source_binding_and_explicit_solver_bound_fail_closed(actual,tmp_path):
    with pytest.raises(ValueError,match="alpha solver bound"):
        fit_minimal_setup_ingot_lgm(actual,SOURCE,alpha_upper_bound=0.)
    (tmp_path/"simulation.xml").write_bytes((SOURCE/"simulation.xml").read_bytes().replace(
        b"<InitialValue>0.03</InitialValue>",b"<InitialValue>0.04</InitialValue>",1))
    with pytest.raises(ValueError,match="differs from resolved actual basket"):
        fit_minimal_setup_ingot_lgm(actual,tmp_path,alpha_upper_bound=.1)


def test_hash_consistent_nonempty_constant_reversion_grid_rejected_before_fit(tmp_path):
    if not (SOURCE/"simulation.xml").is_file():
        pytest.skip("pinned original MinimalSetup inputs unavailable")
    for name in ("ore.xml","simulation.xml","todaysmarket.xml","curveconfig.xml",
                 "conventions.xml","market_20160205_flat.txt"):
        copy2(SOURCE/name,tmp_path/name)
    simulation=tmp_path/"simulation.xml"
    tree=ET.parse(simulation)
    node=tree.find("./CrossAssetModel/InterestRateModels/LGM[@ccy='EUR']/Reversion/TimeGrid")
    assert node is not None and not (node.text or "").strip()
    node.text="1.0"
    tree.write(simulation,encoding="unicode")
    mutated=build_minimal_setup_actual_eur_basket(tmp_path,through_date=date(2040,2,5))
    assert dict(mutated.basket.observation.source_hashes)["simulation.xml"]==sha256(simulation.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match="constant HullWhite reversion requires an empty TimeGrid"):
        fit_minimal_setup_ingot_lgm(mutated,tmp_path,alpha_upper_bound=.1)
