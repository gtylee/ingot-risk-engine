"""Run-local credit indexing preserves selected market and provenance contracts."""
from datetime import date
from hashlib import sha256
from types import SimpleNamespace

import pytest

from ingot.adapters.market_inputs.credit_quote_index import CreditQuoteIndex
from ingot.adapters.report_inputs.curvebuilding_credit import build_credit_series
from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.scenario_inputs import exposure_exercise_credit as exercise
from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedMarketRole, ResolvedObjectMapping


ASOF = date(2020, 1, 2)
DATES = (ASOF, date(2021, 1, 4), date(2022, 1, 3))
CONVENTIONS = b"<Conventions><CDS><Id>CDS</Id><Calendar>WeekendsOnly</Calendar></CDS></Conventions>"


def _source(n=3):
    names = tuple(f"CP{i}" for i in range(n))
    references = {name: f"Default/EUR/{name}" for name in names}
    nodes, market = [], []
    for i, name in enumerate(names):
        recovery, hazard = f"RECOVERY_RATE/RATE/{name}/SNR/EUR", f"HAZARD_RATE/RATE/{name}/SNR/EUR/5Y"
        nodes.append(f"""<DefaultCurve><CurveId>{name}</CurveId>
          <Currency>EUR</Currency><Type>HazardRate</Type><DayCounter>A365</DayCounter>
          <RecoveryRate>{recovery}</RecoveryRate><Quotes><Quote>{hazard}</Quote></Quotes>
          <Conventions>CDS</Conventions></DefaultCurve>""")
        market.extend((f"20200102 {recovery} .4", f"20200102 {hazard} {0.01+i*0.00001}"))
    config = ("<CurveConfiguration><DefaultCurves>" + "".join(nodes)
              + "</DefaultCurves></CurveConfiguration>").encode()
    raw = "\n".join(market).encode()
    role = ResolvedMarketRole("simulation", "sim", "sim", {
        "DefaultCurves": ResolvedObjectMapping("DefaultCurves", "credit", references, {
            name: "credit" for name in names})})
    return names, config, raw, role


def _series(names, config, raw, role):
    return build_credit_series(tuple(("credit", name, role.objects["DefaultCurves"].values[name])
        for name in names), curve_config=config, conventions=CONVENTIONS, market_data=raw,
        pricing_role=role, yields={}, asof=ASOF, grid=tuple((d.isoformat(), d) for d in DATES))


def test_run_local_index_reads_once_and_matches_individual_curves():
    names, config, raw, role = _source(10)

    class CountedBytes(bytes):
        decodes = 0

        def decode(self, *args, **kwargs):
            self.decodes += 1
            return super().decode(*args, **kwargs)

    counted = CountedBytes(raw + b"\n20200102 IRRELEVANT nan too-many-columns\nmalformed")
    values, errors, residuals = _series(names, config, counted, role)
    assert counted.decodes == 1
    assert not errors and len(values) == len(names) == len(residuals)
    for name in names:
        individual, errors, _ = _series((name,), config, raw, role)
        assert not errors
        assert values[role.objects["DefaultCurves"].values[name]] == next(iter(individual.values()))


@pytest.mark.parametrize(("line", "message"), [
    ("20200102 HAZARD_RATE/RATE/CP0/SNR/EUR/5Y .2", "conflicting duplicate market quote"),
    ("20190101 HAZARD_RATE/RATE/CP0/SNR/EUR/5Y extra column", "malformed market quote"),
    ("20200102 HAZARD_RATE/RATE/CP0/SNR/EUR/5Y nan", "nonfinite market quote"),
])
def test_invalid_selected_curve_only_blocks_its_own_reference(line, message):
    names, config, raw, role = _source(2)
    values, blockers, _ = _series(names, config, raw + b"\n" + line.encode(), role)
    assert set(values) == {"Default/EUR/CP1"}
    assert set(blockers) == {"Default/EUR/CP0"}
    assert message in blockers["Default/EUR/CP0"]


def test_selected_and_strict_date_shape_policies():
    raw = b"2020-01-02 key .1\n20190101 key ERROR\n20200102 key .1\n20200102 unused garbage"
    index = CreditQuoteIndex(raw, {"key"}, ASOF)
    assert index.read({"key"}) == {"key": .1}
    assert index.read(("key",), style="spread") == {"key": .1}
    index = CreditQuoteIndex(b"2020-01-02 key .1", {"key"}, ASOF)
    assert index.read({"key"}) == {"key": .1}
    with pytest.raises(ValueError, match="missing market quote key"):
        index.read(("key",), style="spread")
    index = CreditQuoteIndex(raw + b"\nbad", {"key"}, ASOF)
    assert index.read({"key"}) == {"key": .1}
    with pytest.raises(ValueError, match="market row must"):
        index.read(("key",), style="spread")
    direct = CreditQuoteIndex(b"20200102 key .1 # comment", {"key"}, ASOF, strip_comments=True)
    assert direct.read({"key"}, style="direct") == {"key": .1}


def _assembly(tmp_path):
    names, config, market, role = _source(2)
    mapping = role.objects["DefaultCurves"]
    role = ResolvedMarketRole("simulation", "sim", "sim", {
        "DefaultCurves": ResolvedObjectMapping("DefaultCurves", "credit",
            {**mapping.values, "Alias": mapping.values["CP0"], "DifferentSource": mapping.values["CP0"]},
            {**mapping.source_ids, "Alias": "credit", "DifferentSource": "other"})})
    data = {"curveConfigFile": config, "conventionsFile": CONVENTIONS, "marketDataFile": market}
    files = {name: tmp_path / name for name in data}
    for name, path in files.items():
        path.write_bytes(data[name])
    return SimpleNamespace(roles={"simulation": SimpleNamespace(selector=role)},
        asof=ASOF, source_files=files, source_sha256={
            name: sha256(raw).hexdigest() for name, raw in data.items()}, available_curves={})


def test_ccs_aliases_one_index_and_exact_reference_recovery(tmp_path, monkeypatch):
    assembly = _assembly(tmp_path)
    real = CreditQuoteIndex.__init__
    indexes = []
    def counted(self, *args, **kwargs):
        indexes.append(self)
        return real(self, *args, **kwargs)
    monkeypatch.setattr(CreditQuoteIndex, "__init__", counted)
    result = build_selected_ccs_credit(assembly, ("CP0", "Alias", "CP1"), DATES,
                                       market_role="simulation")
    values, recovery, references, digest = result
    assert len(indexes) == 1
    assert len(values) == len(recovery) == 2
    assert references["CP0"] == references["Alias"]
    assert recovery == {"Default/EUR/CP0": .4, "Default/EUR/CP1": .4}
    assert len(digest) == 64
    assembly.source_files["marketDataFile"].write_bytes(b"changed")
    with pytest.raises(UnsupportedInputError, match="selected CCS credit source changed"):
        build_selected_ccs_credit(assembly, ("CP0",), DATES, market_role="simulation")


def test_exercise_same_reference_and_source_reuses_curve_not_other_source(tmp_path, monkeypatch):
    assembly = _assembly(tmp_path)
    csa = SimpleNamespace(inactive_netting_sets=frozenset({"N1", "N2", "N3", "N4"}),
                          active_netting_sets=frozenset(), assert_unchanged=lambda: None)
    original = exercise._source_hazard_curve
    calls = []
    def counted(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(exercise, "_source_hazard_curve", counted)
    result = exercise.resolve_exercise_credit(assembly, csa, ("N1", "N2", "N3", "N4"),
        {"N1": "CP0", "N2": "CP0", "N3": "Alias", "N4": "DifferentSource"}, DATES)
    assert len(calls) == 2 and calls[0]["market_index"] is calls[1]["market_index"]
    assert result["N1"] is result["N2"] is result["N3"]
    assert result["N4"][0].source_digest != result["N1"][0].source_digest
    assert result["N4"][1] == result["N1"][1]
    assert result["N1"][1][0] == 1.0
    assembly.source_files["marketDataFile"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="selected exercise credit source changed"):
        exercise.resolve_exercise_credit(assembly, csa, ("N1",), {"N1": "CP0"}, DATES)
