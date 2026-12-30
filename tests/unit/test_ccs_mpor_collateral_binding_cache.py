"""Run-local CSA source bindings never merge economic agreement terms."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from ingot.adapters.report_inputs import exposure_ccs_mpor_collateral as collateral
from ingot.collateral.ore_request_types import NettingSetTerms
from ingot.errors import UnsupportedInputError


def _terms():
    return NettingSetTerms("A", "EUR", "EUR-EONIA", 0., 0., 0., 0., 0., "FIXED",
                           "1D", "1D", "2W", 14, 0., 0., ("EUR",))


def test_binding_cache_preserves_exact_source_key_and_independent_terms(monkeypatch):
    calls, guards = [], []
    assembly = SimpleNamespace(source_sha256={"oreXml": "ore-a", "fixingDataFile": "fix-a"},
                               assert_sources_unchanged=lambda: guards.append("guard"))
    cube, scenarios = object(), object()

    def bind(assembly, cube, scenarios, terms, source):
        calls.append((assembly, cube, scenarios, terms.netting_set_id, source))
        nums = np.array([[1., 1.01]])
        nums.setflags(write=False)
        return object(), nums

    monkeypatch.setattr(collateral, "bind_ccs_mpor_collateral_inputs", bind)
    eur = _terms()
    terms = {
        "A": eur,
        "B": replace(eur, netting_set_id="B", currency="USD", remuneration_index="USD-FedFunds",
                     eligible_collateral_currencies=("USD",)),
        "C": replace(eur, netting_set_id="C", threshold_pay=100_000., independent_amount_held=300.),
        # Distinct overnight index despite identical CSA currency.
        "D": replace(eur, netting_set_id="D", remuneration_index="EUR-ESTER"),
        # Same exact index string but distinct currency must never alias.
        "E": replace(eur, netting_set_id="E", currency="GBP", eligible_collateral_currencies=("GBP",)),
    }
    rows = list(collateral.iter_ccs_mpor_collateral_inputs(assembly, cube, scenarios, terms, "scen-a"))
    assert [(label, term) for label, term, *_ in rows] == list(terms.items())
    assert [call[3] for call in calls] == ["A", "B", "D", "E"]
    assert len(guards) == 1  # a cache hit still validates bound source bytes
    assert rows[0][2] is rows[2][2] and rows[0][3] is rows[2][3]
    assert len({id(row[2]) for row in rows}) == 4
    assert not rows[0][3].flags.writeable

    # A different source/scenario run is a fresh binding, not a global cache.
    assembly2 = SimpleNamespace(source_sha256={"oreXml": "ore-b", "fixingDataFile": "fix-b"},
                                assert_sources_unchanged=lambda: None)
    for candidate, source in ((assembly, "scen-b"), (assembly2, "scen-a"), (assembly, "scen-a")):
        next_rows = list(collateral.iter_ccs_mpor_collateral_inputs(
            candidate, cube, scenarios, {"A": eur, "C": terms["C"]}, source))
        assert next_rows[0][2] is next_rows[1][2]
        assert next_rows[0][2] is not rows[0][2]
    assert len(calls) == 7


def test_reused_binding_rejects_source_mutation_before_yield(monkeypatch, tmp_path):
    source = tmp_path / "selected-fixing.txt"
    source.write_text("original")
    digest = sha256(source.read_bytes()).hexdigest()

    def assert_unchanged():
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise UnsupportedInputError("resolved fixing source changed")

    assembly = SimpleNamespace(source_sha256={"fixingDataFile": digest},
                               assert_sources_unchanged=assert_unchanged)
    calls = []

    def bind(assembly, *_):
        assert_unchanged()
        calls.append("bound")
        return object(), np.ones((2, 2))

    monkeypatch.setattr(collateral, "bind_ccs_mpor_collateral_inputs", bind)
    terms = _terms()
    stream = collateral.iter_ccs_mpor_collateral_inputs(
        assembly, object(), object(), {"A": terms, "B": replace(terms, netting_set_id="B")}, "scenario")
    assert next(stream)[0] == "A"
    source.write_text("changed")
    with pytest.raises(UnsupportedInputError, match="source changed"):
        next(stream)
    assert calls == ["bound"]


def test_empty_active_agreements_do_not_access_source_bindings():
    assert list(collateral.iter_ccs_mpor_collateral_inputs(None, None, None, {}, "scenario")) == []
