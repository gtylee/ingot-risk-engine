from datetime import date
from pathlib import Path

from ingot.provenance import (ArtifactRecord, ImplementationIdentity, InputArtifact,
                              RunManifest, RunSpecification, canonical_digest,
                              semantic_digest)
from ingot.scenario_identity import ScenarioIdentity


def sample_spec(root: Path, *, quote: str = "0.025", convention: str = "ACT/360",
                fixing: str = "0.024", policies=None) -> RunSpecification:
    source = root / "raw-inputs"
    source.mkdir(parents=True, exist_ok=True)
    values = {"quotes.txt": quote, "conventions.txt": convention, "fixings.txt": fixing}
    roles = {"quotes.txt": "market_quote_raw", "conventions.txt": "conventions_raw",
             "fixings.txt": "fixings_raw"}
    artifacts = []
    for name, content in values.items():
        path = source / name
        path.write_text(content + "\n", encoding="utf-8")
        artifacts.append(InputArtifact.from_file(roles[name], f"Input/{name}", path))
    parsed = {
        "market_quotes": semantic_digest({"EUR-OIS-1Y": float(quote)}),
        "conventions": semantic_digest({"EUR-OIS": convention}),
        "fixings": semantic_digest({"EUR-EURIBOR-6M": {"2026-12-03": float(fixing)}}),
    }
    return RunSpecification(
        context={"asof": date(2026, 12, 4), "base_currency": "EUR"},
        analytics=("NPV", "cashflow"),
        policies=policies or {"fixing_policy": "require_observed", "interpolation": "log_linear"},
        registry_digest=canonical_digest({"registry": "eur-v1"}),
        input_artifacts=tuple(artifacts),
        parsed_input_digests=parsed,
    )


def sample_implementation(*, source: str = "ingot-source-v1", dependencies=None) -> ImplementationIdentity:
    return ImplementationIdentity("a" * 40, canonical_digest(source),
                                  dependencies or {"python": "3.11", "quantlib": "1.44"})


def sample_identity(path_ids=(101, 202)) -> ScenarioIdentity:
    return ScenarioIdentity("demo-run", "EUR", "EUR", "LGM", date(2026, 12, 4),
                            "ACT/365F", tuple(path_ids))


def sample_settings(*, rng=None, grid=None) -> dict:
    return {
        "curve_calibration": {"recipe": "EUR-OIS", "quote_ids": ["EUR-OIS-1Y"],
                              "solver_tolerance": 1e-12},
        "rng": rng or {"algorithm": "PCG64", "seed": 19, "draw_order": ["IR:EUR"],
                       "path_ids": [101, 202]},
        "grid": grid or {"dates": ["2026-12-04", "2027-12-04"], "model_times": [0.0, 1.0],
                         "clock": "ACT/365F"},
    }


def sample_manifest(specification: RunSpecification, *, implementation=None,
                    identity=None, settings=None, attempt=None) -> RunManifest:
    result_digest = canonical_digest({"npv": 101.25})
    record = ArtifactRecord("reports/npv.json", result_digest, 15, "json-v1",
                            (1,), ("trade",), True)
    return RunManifest.for_run(
        specification, implementation or sample_implementation(), identity or sample_identity(),
        ({"node_id": "EUR-OIS", "quote_ids": ["EUR-OIS-1Y"]},),
        settings or sample_settings(), (record,), execution_attempt=attempt,
    )
