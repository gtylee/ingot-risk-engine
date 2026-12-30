"""Measure complete selected CCS credit resolution for distinct hazard curves.

Run with the same interpreter on each revision (or installed wheel); use
the result digest to check the valuation/provenance output before comparing
timings. This measures source selection and survival sampling, not full XVA.
"""
from __future__ import annotations

from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.market_types import ResolvedMarketRole, ResolvedObjectMapping


def sample(root, n):
    asof = date(2020, 1, 2)
    dates = tuple(date(year, 1, 2) for year in range(2020, 2026))
    names = tuple(f"CP{i}" for i in range(n))
    references = {name: f"Default/EUR/{name}" for name in names}
    nodes, market = [], [f"20200102 UNRELATED/QUOTE/{i} .1" for i in range(8_200)]
    for i, name in enumerate(names):
        recovery = f"RECOVERY_RATE/RATE/{name}/SNR/EUR"
        hazard = f"HAZARD_RATE/RATE/{name}/SNR/EUR/5Y"
        nodes.append(f"""<DefaultCurve><CurveId>{name}</CurveId><Currency>EUR</Currency>
            <Type>HazardRate</Type><DayCounter>A365</DayCounter><RecoveryRate>{recovery}</RecoveryRate>
            <Quotes><Quote>{hazard}</Quote></Quotes><Conventions>CDS</Conventions></DefaultCurve>""")
        market.extend((f"20200102 {recovery} .4", f"20200102 {hazard} {0.01+i*.00001}"))
    data = dict(curveConfigFile=("<CurveConfiguration><DefaultCurves>" + "".join(nodes)
        + "</DefaultCurves></CurveConfiguration>").encode(),
        conventionsFile=b"<Conventions><CDS><Id>CDS</Id><Calendar>WeekendsOnly</Calendar></CDS></Conventions>",
        marketDataFile="\n".join(market).encode())
    files = {name: root/name for name in data}
    for name, raw in data.items():
        files[name].write_bytes(raw)
    role = ResolvedMarketRole("simulation", "sim", "sim", {"DefaultCurves": ResolvedObjectMapping(
        "DefaultCurves", "credit", references, {name: "credit" for name in names})})
    assembly = SimpleNamespace(roles={"simulation": SimpleNamespace(selector=role)}, asof=asof,
        source_files=files, source_sha256={name: sha256(raw).hexdigest() for name, raw in data.items()},
        available_curves={})
    result = build_selected_ccs_credit(assembly, names, dates, market_role="simulation")
    elapsed = []
    for _ in range(5):
        start = perf_counter()
        current = build_selected_ccs_credit(assembly, names, dates, market_role="simulation")
        elapsed.append(perf_counter() - start)
        assert current == result
    return dict(entities=n, rows=len(market), survival_points=len(dates), digest=result[-1],
                median_seconds=median(elapsed), min_seconds=min(elapsed), max_seconds=max(elapsed))


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        print(json.dumps([sample(Path(temp), n) for n in (1, 10, 100)], indent=2))
