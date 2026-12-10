# Run provenance

`ingot.provenance` records what a run means, what code produced it, and which
files were published. It uses the existing `ScenarioIdentity` and existing
market, curve, collateral, and cashflow types. Provenance records do not create
another market graph, curve registry, or scenario identity.

## Semantic identity

`RunSpecification` contains a valuation context, active analytics, policies,
the registry digest, raw `InputArtifact` records, and parsed input digests.
Hash raw source files with `InputArtifact.from_file`; hash parsed meaning after
parsing with `InputArtifact.from_value` or `semantic_digest`. Use logical names
such as `Input/market.txt`, never checkout paths. The raw digest changes when
source bytes change; the parsed digest changes when selected semantic values
change. Record quotes, conventions, configuration, and fixings separately so
a change is easy to identify.

`ImplementationIdentity` records the Git commit, a SHA-256 digest of the
relevant source files, and resolved dependency versions. `digest_files` hashes
source files by stable logical name, independent of checkout location. A dirty
checkout is represented by its base commit plus the digest of the current
source tree.

The manifest records the specification digest, implementation, existing
`ScenarioIdentity` when applicable, graph records, numeric settings, and
artifact records. Put selected market graph edges and curve calibration
details in `graph_records` and `numeric_settings`; keep the original
`MarketSnapshot` and `BuiltMarket` as the shared market objects. Calibration
settings should include the helper recipe, quote IDs, interpolation, tolerances,
and curve clock/conventions that were used.

For simulation, include the RNG algorithm, seed, draw order, path IDs, grid
dates and model times, model clock, and any antithetic or stream-partitioning
rules. The pinned native Engine generator call also binds the random sequence
type, process time grid, and seed, so these belong in run settings when they
apply. Include numeric solver tolerances and approximation choices.
`ContinuousCurveView` contains callable functions and is intentionally not a
serializable record; save its explicit calibration metadata and the existing
curve fingerprint instead.

An artifact record includes its relative path, content digest, byte size,
schema version, optional shape and axis names, and completeness flag. Set
`complete=True` only after an artifact is fully written. Non-finite numbers,
callbacks, filesystem paths, and reserved serialization keys are rejected by
the canonical serializer.

`RunSpecification` recursively snapshots maps, sequences, dataclasses, and enum
values at construction. Its canonical JSON is published in the manifest beside
the specification digest, and verification recomputes the digest from that
published specification. Opaque values, cycles, callbacks, and paths are
rejected instead of being retained by reference.

The semantic fingerprint covers the specification, implementation,
`ScenarioIdentity`, graph records, numeric settings, and output artifact
digests/contracts. It excludes the execution attempt ID, timestamps, elapsed
time, cache-hit metadata, status, and output location. Re-running identical
semantics in a different directory therefore yields the same semantic
fingerprint while the manifest records separate execution attempts and cache
reuse separately.

## Local publication

`publish_run` copies regular local artifact files into a private staging
directory, streams their SHA-256 digests, validates expected digests and
completeness, writes `manifest.json` last, verifies the staged result, and
atomically renames the directory into place. Existing run names are never
overwritten. Failed copies, digest mismatches, incomplete artifacts, and
verification errors leave no published success manifest. Use
`verify_published_run` before consuming artifacts; it checks the manifest
fingerprint, all file digests and sizes, and the absence of missing, extra, or
symlinked paths.

## Synthetic relocation and quote-change demo

This self-contained example publishes the same synthetic run under two
relocated roots, then changes one quote. It prints `True` for the relocated
pair and `True` for the quote change.

```python
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from ingot.provenance import (
    ArtifactSource, ImplementationIdentity, InputArtifact, RunSpecification,
    canonical_digest, publish_run, semantic_digest,
)
from ingot.scenario_identity import ScenarioIdentity


def specification(root: Path, quote: float) -> RunSpecification:
    quote_file = root / "Input" / "quote.txt"
    quote_file.parent.mkdir(parents=True, exist_ok=True)
    quote_file.write_text(f"EUR-OIS-1Y {quote:.6f}\n", encoding="utf-8")
    return RunSpecification(
        context={"asof": date(2026, 12, 4), "base_currency": "EUR"},
        analytics=("NPV",),
        policies={"fixing_policy": "observed_only", "interpolation": "log_linear"},
        registry_digest=canonical_digest(value={"curve_registry": "eur-v1"}),
        input_artifacts=(InputArtifact.from_file(role="market_quote_raw", logical_name="Input/quote.txt",
            path=quote_file),),
        parsed_input_digests={"market_quotes": semantic_digest(value={"EUR-OIS-1Y": quote})},
    )


implementation = ImplementationIdentity(
    commit="a" * 40,
    source_digest=canonical_digest(value={"source": "synthetic-demo-v1"}),
    dependencies={"python": "3.11", "quantlib": "1.44"},
)
identity = ScenarioIdentity(run_id="demo", base_currency="EUR", measure_currency="EUR", measure="LGM",
    clock_reference_date=date(2026, 12, 4), day_counter="ACT/365F", path_ids=(0,))
settings = {
    "curve_calibration": {"recipe": "EUR-OIS", "quote_ids": ["EUR-OIS-1Y"], "tolerance": 1e-12},
    "rng": {"algorithm": "PCG64", "seed": 17, "draw_order": ["IR:EUR"], "path_ids": [0]},
    "grid": {"dates": ["2026-12-04", "2027-12-04"], "model_times": [0.0, 1.0],
             "clock": "ACT/365F"},
}

with TemporaryDirectory() as temporary:
    base = Path(temporary)
    fingerprints = []
    for name, quote in (("relocation-a", 0.025), ("relocation-b", 0.025), ("quote-change", 0.026)):
        root = base / name
        run_spec = specification(root, quote)
        output = root / "output" / "npv.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"trade": "swap-1", "npv": quote}), encoding="utf-8")
        published = publish_run(
            output_root=root / "runs", run_name="demo-run", specification=run_spec,
            implementation=implementation,
            artifacts=(ArtifactSource(logical_path="reports/npv.json", source_path=output,
                schema="json-v1", shape=(1,), axes=("trade",)),),
            scenario_identity=identity,
            graph_records=({"node_id": "EUR-OIS", "quote_ids": ["EUR-OIS-1Y"]},),
            numeric_settings=settings,
        )
        fingerprints.append(json.loads((published / "manifest.json").read_text())["semantic_fingerprint"])
    print(fingerprints[0] == fingerprints[1])  # True: only location and attempt changed
    print(fingerprints[0] != fingerprints[2])  # True: the raw and parsed quote changed
```

Run the focused checks with:

```bash
PYTHONPATH=src python -m pytest tests/unit/provenance -q
```
