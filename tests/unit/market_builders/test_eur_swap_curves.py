
from tests.fixtures.test_source_roots import NATIVE_ROOT
from datetime import date
from pathlib import Path
from hashlib import sha256
import subprocess
import sys

import pytest
import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.ore_eur_swap_curves import EurSwapMarketSources, build_eur_swap_curve_closure


SOURCE = NATIVE_ROOT / 'Examples/Input'
HASHES = {
    "curveConfigFile": "56d75f9e4c4dfffae1e458166bb4e6423fe92bee50b0f6e83242c0ef3b2ec71f",
    "conventionsFile": "50fd8c8dfb6a100f98a09eb4d9fcd05f5fedb954d787283a667ae5e0bcf76eef",
    "marketDataFile": "9b153ae406f2d1abe5e719e2a12c07edb33a0b14cef6b6b42aeedd8620d870aa",
    "marketConfigFile": "efab25ee9fa6883c75b2d8ada72bbdb38deb294834e6639570777acb6ddd6433",
}
SOURCE_FILES = {
    "curveConfigFile": "curveconfig.xml",
    "conventionsFile": "conventions.xml",
    "marketDataFile": "market_20160205.txt",
    "marketConfigFile": "todaysmarket.xml",
}
ASOF = date(2016, 2, 5)


def _sources(directory=SOURCE):
    return EurSwapMarketSources(directory / "curveconfig.xml", directory / "conventions.xml",
                                directory / "market_20160205.txt", directory / "todaysmarket.xml")


def _pricing_role(directory=SOURCE):
    return resolve_pricing_configuration(directory / "todaysmarket.xml", "default")


def _build(directory=SOURCE):
    return build_eur_swap_curve_closure(
        _sources(directory), ASOF, _pricing_role(directory),
        required_indices=("EUR-EONIA", "EUR-EURIBOR-6M"))


@pytest.fixture(scope="module")
def source():
    if not SOURCE.is_dir():
        pytest.skip("pinned original ORE Examples source is unavailable")
    from hashlib import sha256
    for key, expected in HASHES.items():
        assert sha256((SOURCE / SOURCE_FILES[key]).read_bytes()).hexdigest() == expected
    return SOURCE


def test_source_configured_eur_curve_closure_clean_and_warm(source):
    old = ql.Settings.instance().evaluationDate
    first = _build(source)
    second = _build(source)
    assert first == second
    assert ql.Settings.instance().evaluationDate == old
    assert first.asof == ASOF
    assert first.discount.roles == ("discount:EUR", "forward:EUR-EONIA")
    assert first.euribor_6m.roles == ("forward:EUR-EURIBOR-6M",)
    assert len(first.discount.quote_ids) == 32
    assert len(first.euribor_6m.quote_ids) == 14
    assert first.skipped_empty_fra_segment
    assert dict(first.source_hashes) == HASHES
    assert first.requested_pricing_configuration == "default"
    assert first.selected_pricing_configuration == "default"
    assert all(not qid.startswith("ZERO/") for qid in
               first.discount.quote_ids + first.euribor_6m.quote_ids)
    assert max(abs(r) for _, r in first.discount.residuals) <= 1e-10
    assert max(abs(r) for _, r in first.euribor_6m.residuals) <= 1e-10


def test_unsupported_index_roles_are_explicitly_rejected(source):
    with pytest.raises(UnsupportedInputError, match="requested index roles exceed"):
        build_eur_swap_curve_closure(
            _sources(source), ASOF, _pricing_role(source),
            required_indices=("EUR-EURIBOR-6M", "USD-LIBOR-3M"))


def test_missing_original_quote_fails_closed(source, tmp_path):
    for name in ("curveconfig.xml", "conventions.xml", "market_20160205.txt", "todaysmarket.xml"):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    market = tmp_path / "market_20160205.txt"
    market.write_text("\n".join(line for line in market.read_text().splitlines()
                                if "MM/RATE/EUR/2D/6M" not in line))
    with pytest.raises(UnsupportedInputError, match="source quote is missing"):
        _build(tmp_path)


def test_hostile_fixing_and_both_coupon_modes_leave_cold_and_warm_equal(source):
    baseline = sha256(repr(_build(source)).encode()).hexdigest()
    script = """
import hashlib, sys
import QuantLib as ql
from pathlib import Path
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.ore_eur_swap_curves import _build, EurSwapMarketSources, build_eur_swap_curve_closure
source = Path(sys.argv[1])
sources = EurSwapMarketSources(source/'curveconfig.xml', source/'conventions.xml',
                               source/'market_20160205.txt', source/'todaysmarket.xml')
role = resolve_pricing_configuration(source/'todaysmarket.xml', 'default')
def build():
    return build_eur_swap_curve_closure(sources, __import__('datetime').date(2016, 2, 5), role,
                                        required_indices=('EUR-EONIA', 'EUR-EURIBOR-6M'))
ql.Settings.instance().evaluationDate = ql.Date(5, 2, 2016)
ql.Euribor6M().addFixing(ql.Date(5, 2, 2016), .90, True)
ql.Eonia().addFixing(ql.Date(5, 2, 2016), .90, True)
for mode in (ql.IborCoupon.createAtParCoupons, ql.IborCoupon.createIndexedCoupons):
    mode()
    _build.cache_clear()
    cold = build()
    warm = build()
    assert cold == warm
    print(hashlib.sha256(repr(cold).encode()).hexdigest())
"""
    child = subprocess.run((sys.executable, "-c", script, str(source)),
                           capture_output=True, text=True, check=True)
    assert child.stdout.splitlines() == [baseline, baseline]
