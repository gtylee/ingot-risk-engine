"""Pinned GBP normal-swaption basket and independent target repricing."""
from datetime import date
from pathlib import Path
from shutil import copytree

import pytest

from ingot.calibration.minimal_setup_gbp import build_minimal_gbp_swaption_basket


PINNED = Path("/private/tmp/pythonore-e2dff507c/Examples/MinimalSetup/Input")


def test_pinned_gbp_basket_reprices_all_eleven_targets():
    basket = build_minimal_gbp_swaption_basket(PINNED)
    assert basket.observation_id == "SWAPTION/RATE_NVOL/GBP/1Y/1Y/ATM"
    assert basket.observation == .0015
    assert len(basket.targets) == 11
    assert len(basket.source_hashes) == 6
    assert [(x.expiry_tenor, x.swap_tenor) for x in basket.targets] == [
        ("1Y", "19Y"), ("2Y", "18Y"), ("4Y", "16Y"), ("6Y", "14Y"),
        ("8Y", "12Y"), ("10Y", "10Y"), ("12Y", "8Y"), ("14Y", "6Y"),
        ("16Y", "4Y"), ("18Y", "2Y"), ("19Y", "1Y")]
    assert all(x.swap_index == "GBP-CMS-30Y" for x in basket.targets[:-1])
    assert basket.targets[-1].swap_index == "GBP-CMS-1Y"
    assert basket.targets[0].expiry == date(2017, 2, 6)
    assert basket.targets[0].swap_end == date(2036, 2, 6)
    assert len(basket.targets[0].fixed_payments) == 38
    assert len(basket.targets[0].floating_payments) == 38
    assert len(basket.targets[-1].fixed_payments) == 2
    assert len(basket.targets[-1].floating_payments) == 4
    assert max(abs(x.price - x.independent_price) for x in basket.targets) < 1e-12
    assert basket.targets[0].price == pytest.approx(.008798965543339279, abs=1e-12)
    assert basket.targets[-1].price == pytest.approx(.0015920676027540266, abs=1e-12)


@pytest.mark.parametrize("filename,old,new,expected", [
    ("simulation.xml", "<Strikes/>", "<Strikes>0.01</Strikes>", "ATM basket"),
    ("simulation.xml", '<LGM ccy="default">', '<LGM ccy="other">', "default GBP LGM"),
    ("todaysmarket.xml", "SwaptionVolatility/GBP/GBP_SWPTN",
     "SwaptionVolatility/GBP/OTHER", "pinned source"),
    ("curveconfig.xml", "<VolatilityType>Normal</VolatilityType>",
     "<VolatilityType>Lognormal</VolatilityType>", "pinned source"),
    ("market_20160205_flat.txt", "SWAPTION/RATE_NVOL/GBP/1Y/1Y/ATM",
     "SWAPTION/RATE_NVOL/GBP/1Y/2Y/ATM", "pinned source"),
])
def test_selected_gbp_source_mutations_fail_closed(tmp_path, filename, old, new, expected):
    source = tmp_path / "Input"
    copytree(PINNED, source)
    path = source / filename
    assert old in path.read_text()
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ValueError, match=expected):
        build_minimal_gbp_swaption_basket(source)
