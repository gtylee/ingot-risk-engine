from hashlib import sha256

import pytest

from ingot.adapters.report_inputs.minimal_setup_simulation import (
    _source_simulation_bytes,
)


def test_simulation_artifact_input_uses_the_resolved_file_directly(tmp_path):
    source = tmp_path / "resolved" / "custom-simulation.xml"
    source.parent.mkdir()
    payload = b"<Simulation><Parameters><Samples>1000</Samples></Parameters></Simulation>\n"
    source.write_bytes(payload)

    assert _source_simulation_bytes(source, sha256(payload).hexdigest()) == payload


def test_simulation_artifact_input_rejects_source_hash_mismatch(tmp_path):
    source = tmp_path / "custom-simulation.xml"
    source.write_bytes(b"<Simulation/>\n")

    with pytest.raises(ValueError, match="simulation XML differ"):
        _source_simulation_bytes(source, "0" * 64)
