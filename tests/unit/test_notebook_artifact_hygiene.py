"""The live sampling lesson must not regenerate its historical evidence."""
import ast
import json
from pathlib import Path

import pytest


def _export_block():
    source = Path(__file__).parents[2] / "notebooks/18_budgeted_pfe_sampling.ipynb"
    notebook = json.loads(source.read_text())
    cell, = (c for c in notebook["cells"] if c.get("id") == "epe-es-native-study")
    parsed = ast.parse("".join(cell["source"]))
    # Execute the notebook's actual export block alone, with a tiny receipt;
    # the independent full lesson separately tests the numerical experiment.
    start, = (i for i, node in enumerate(parsed.body)
              if isinstance(node, ast.Import) and [n.name for n in node.names] == ["os"])
    block = ast.Module(body=parsed.body[start:start + 3], type_ignores=[])
    assert isinstance(block.body[-1], ast.If)
    return compile(block, str(source), "exec")


def test_notebook_live_receipt_is_opt_in_and_outside_checkout(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    archived = root / "docs/benchmark-results/pfe-tail-means-1210.json"
    archived.parent.mkdir(parents=True)
    archived.write_bytes(b"historical receipt")
    evidence = {"replicates": [1, 2, 3]}

    def execute():
        exec(_export_block(), {"ROOT": root, "Path": Path, "json": json,
                               "tail_evidence": evidence})
        assert archived.read_bytes() == b"historical receipt"

    monkeypatch.delenv("INGOT_NOTEBOOK_ARTIFACT_DIR", raising=False)
    execute()
    assert list(tmp_path.rglob("*.json")) == [archived]

    external = tmp_path / "artifacts"
    monkeypatch.setenv("INGOT_NOTEBOOK_ARTIFACT_DIR", str(external))
    execute()
    assert json.loads((external / "pfe-tail-means-live.json").read_text()) == evidence

    for destination in (archived.parent, tmp_path / "symlink"):
        if destination.name == "symlink":
            destination.symlink_to(archived.parent, target_is_directory=True)
        monkeypatch.setenv("INGOT_NOTEBOOK_ARTIFACT_DIR", str(destination))
        with pytest.raises(ValueError, match="outside the source checkout"):
            execute()
    assert archived.read_bytes() == b"historical receipt"
    assert not (archived.parent / "pfe-tail-means-live.json").exists()
