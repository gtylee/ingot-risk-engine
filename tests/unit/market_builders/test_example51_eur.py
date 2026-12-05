from datetime import date
from pathlib import Path
from hashlib import sha256
import subprocess
import sys

import pytest
import QuantLib as ql

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.market.example51 import build_example51_eur_closure


SOURCE = Path.home() / "Documents/Engine/Examples/Input"
HASHES = {
    "curveconfig.xml": "56d75f9e4c4dfffae1e458166bb4e6423fe92bee50b0f6e83242c0ef3b2ec71f",
    "conventions.xml": "50fd8c8dfb6a100f98a09eb4d9fcd05f5fedb954d787283a667ae5e0bcf76eef",
    "market_20160205.txt": "9b153ae406f2d1abe5e719e2a12c07edb33a0b14cef6b6b42aeedd8620d870aa",
    "todaysmarket.xml": "efab25ee9fa6883c75b2d8ada72bbdb38deb294834e6639570777acb6ddd6433",
}


@pytest.fixture(scope="module")
def source():
    if not SOURCE.is_dir():
        pytest.skip("pinned original ORE Examples source is unavailable")
    from hashlib import sha256
    for name, expected in HASHES.items():
        assert sha256((SOURCE / name).read_bytes()).hexdigest() == expected
    return SOURCE


def test_original_example51_eur_closure_clean_and_warm(source):
    old = ql.Settings.instance().evaluationDate
    first = build_example51_eur_closure(source)
    second = build_example51_eur_closure(source)
    assert first == second
    assert ql.Settings.instance().evaluationDate == old
    assert first.asof == date(2016, 2, 5)
    assert first.discount.roles == ("discount:EUR", "forward:EUR-EONIA")
    assert first.euribor_6m.roles == ("forward:EUR-EURIBOR-6M",)
    assert len(first.discount.quote_ids) == 32
    assert len(first.euribor_6m.quote_ids) == 14
    assert first.skipped_empty_fra_segment
    assert dict(first.source_hashes) == HASHES
    assert all(not qid.startswith("ZERO/") for qid in
               first.discount.quote_ids + first.euribor_6m.quote_ids)
    assert max(abs(r) for _, r in first.discount.residuals) <= 1e-10
    assert max(abs(r) for _, r in first.euribor_6m.residuals) <= 1e-10


def test_other_required_currencies_are_explicitly_rejected(source):
    with pytest.raises(UnsupportedInputError, match="other required currencies"):
        build_example51_eur_closure(source, required_currencies=("EUR", "USD"))


def test_missing_original_quote_fails_closed(source, tmp_path):
    for name in ("curveconfig.xml", "conventions.xml", "market_20160205.txt", "todaysmarket.xml"):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    market = tmp_path / "market_20160205.txt"
    market.write_text("\n".join(line for line in market.read_text().splitlines()
                                if "MM/RATE/EUR/2D/6M" not in line))
    with pytest.raises(UnsupportedInputError, match="source quote is missing"):
        build_example51_eur_closure(tmp_path)


def test_hostile_fixing_and_both_coupon_modes_leave_cold_and_warm_equal(source):
    baseline = sha256(repr(build_example51_eur_closure(source)).encode()).hexdigest()
    script = """
import hashlib, sys
import QuantLib as ql
from pathlib import Path
from ingot.market.example51 import _build, build_example51_eur_closure
source = Path(sys.argv[1])
ql.Settings.instance().evaluationDate = ql.Date(5, 2, 2016)
ql.Euribor6M().addFixing(ql.Date(5, 2, 2016), .90, True)
ql.Eonia().addFixing(ql.Date(5, 2, 2016), .90, True)
for mode in (ql.IborCoupon.createAtParCoupons, ql.IborCoupon.createIndexedCoupons):
    mode()
    _build.cache_clear()
    cold = build_example51_eur_closure(source)
    warm = build_example51_eur_closure(source)
    assert cold == warm
    print(hashlib.sha256(repr(cold).encode()).hexdigest())
"""
    child = subprocess.run((sys.executable, "-c", script, str(source)),
                           capture_output=True, text=True, check=True)
    assert child.stdout.splitlines() == [baseline, baseline]
