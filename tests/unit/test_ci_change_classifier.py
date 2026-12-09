"""The change-only CI gate uses actual committed trees, never working copy data."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
from textwrap import dedent

import pytest

from scripts.classify_ci_changes import classify


PROJECT = Path(__file__).resolve().parents[2]
CLASSIFIER = PROJECT / "scripts" / "classify_ci_changes.py"


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout.strip()


def write(repo: Path, path: str, value: str | bytes):
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        file.write_bytes(value)
    else:
        file.write_text(value, encoding="utf-8")


def commit(repo: Path, message: str = "change") -> str:
    git(repo, "add", "--all")
    git(repo, "commit", "--allow-empty", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def notebook():
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "language": "python"}},
        "cells": [
            {"cell_type": "markdown", "id": "intro", "metadata": {}, "source": "Some prose"},
            {"cell_type": "code", "id": "code-1", "metadata": {
                "tags": ["parameters"],
                "execution": {"iopub.execute_input": "2026-12-09T12:01:00Z"},
            }, "source": ["x = 1\n", "print(x)"], "execution_count": 1,
             "outputs": [{"output_type": "stream", "name": "stdout", "text": ["1\n"]}]},
            {"cell_type": "code", "id": "code-2", "metadata": {}, "source": "x += 1",
             "execution_count": None, "outputs": []},
        ],
    }


def write_notebook(repo, value, path="notebooks/demo.ipynb"):
    write(repo, path, json.dumps(value))


@pytest.fixture
def repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "CI fixture")
    git(repo, "config", "user.email", "fixture@example.invalid")
    git(repo, "config", "commit.gpgsign", "false")
    git(repo, "config", "core.autocrlf", "false")
    git(repo, "config", "core.filemode", "true")
    write(repo, "README.md", "# Project")
    write(repo, "docs/guide.md", "Original guidance")
    write(repo, "src/example.py", "VALUE = 1\n")
    write_notebook(repo, notebook())
    write(repo, "scripts/classify_ci_changes.py", CLASSIFIER.read_bytes())
    return repo, commit(repo, "base")


def push_event(base, head, **overrides):
    return {
        "before": base, "after": head, "ref": "refs/heads/main",
        "created": False, "deleted": False, "forced": False, **overrides,
    }


def decide_push(repo, base, head, **overrides):
    return classify(repo, event_name="push", event=push_event(base, head, **overrides),
                    checkout_sha=head)


def test_prose_assets_and_markdown_output_only_notebook_skip(repository):
    repo, base = repository
    write(repo, "README.md", "# Updated")
    write(repo, "docs/a new guide.md", "UTF-8 explanation: £")
    write(repo, "notebooks/README.md", "Notebook index")
    # Valid, one-pixel PNG (bounded ordinary raster asset).
    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360000000020001e221bc330000000049454e44ae426082"
    )
    write(repo, "docs/figure.png", png)
    updated = notebook()
    updated["cells"][0]["source"] = ["Better ", "explanation"]
    updated["cells"].append({"cell_type": "markdown", "id": "extra", "metadata": {},
                             "source": "More prose"})
    cell = updated["cells"][1]
    cell["source"] = "x = 1\nprint(x)"  # exact source, only JSON representation
    cell["execution_count"] = 15
    cell["metadata"]["execution"] = {"shell.execute_reply": "2026-12-09T13:30:00Z"}
    cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": "different output"}]
    write_notebook(repo, updated)
    head = commit(repo)
    assert not decide_push(repo, base, head).run_full
    # An uncommitted code edit is not part of the exact Git event tree.
    write(repo, "src/example.py", "VALUE = 999\n")
    assert not decide_push(repo, base, head).run_full


@pytest.mark.parametrize("path", [
    "src/example.py", "scripts/benchmark.py", "tests/unit/test_math.py",
    "tests/fixtures/input.json", "tests/fixtures/README.md", "pyproject.toml",
    ".github/workflows/ci.yml", "docs/benchmark-results/receipt.json",
    "docs/script.py", "examples/README.md", "AGENTS.md", "unknown.txt",
    "docs/picture.svg", "notebooks/helper.py", "notebooks/data.json",
    "notebooks/config.toml", "examples/demo.ipynb", "src/demo.ipynb",
])
def test_mixed_doc_and_unknown_or_code_path_requires_full(repository, path):
    repo, base = repository
    write(repo, "README.md", "# Updated")
    commit(repo, "docs")
    write(repo, path, "changed")
    head = commit(repo, "second commit")
    # A single push may contain several commits, not just HEAD^.
    assert decide_push(repo, base, head).run_full


def test_comparison_uses_whole_push_even_when_final_commit_is_docs_only(repository):
    repo, base = repository
    write(repo, "src/example.py", "VALUE = 2\n")
    code = commit(repo, "code first")
    write(repo, "README.md", "# Update")
    head = commit(repo, "prose last")
    assert decide_push(repo, base, head).run_full
    assert not decide_push(repo, code, head).run_full


@pytest.mark.parametrize("edit", [
    "source", "code_order", "code_added", "code_removed", "code_id",
    "code_metadata", "metadata_numeric_type", "kernel", "raw_cell",
    "unknown_field", "invalid_output", "duplicate_id", "format", "new_notebook",
])
def test_notebook_changes_have_explicit_structural_boundary(repository, edit):
    repo, base = repository
    updated = notebook()
    first = updated["cells"][1]
    if edit == "source":
        first["source"] = "x = 2"
    elif edit == "code_order":
        updated["cells"][1:] = reversed(updated["cells"][1:])
    elif edit == "code_added":
        updated["cells"].append({**deepcopy(first), "id": "new-code"})
    elif edit == "code_removed":
        updated["cells"].pop()
    elif edit == "code_id":
        first["id"] = "new-id"
    elif edit == "code_metadata":
        first["metadata"]["tags"] = ["different"]
    elif edit == "metadata_numeric_type":
        # First commit a baseline with type-sensitive metadata.
        original = notebook()
        original["cells"][1]["metadata"]["example"] = 1
        write_notebook(repo, original)
        base = commit(repo, "metadata baseline")
        first["metadata"]["example"] = True
    elif edit == "kernel":
        updated["metadata"]["kernelspec"]["name"] = "another-kernel"
    elif edit == "raw_cell":
        updated["cells"].append({"cell_type": "raw", "id": "raw", "metadata": {},
                                 "source": "raw content"})
    elif edit == "unknown_field":
        first["unknown"] = "data"
    elif edit == "invalid_output":
        first["outputs"] = [{"output_type": "unknown"}]
    elif edit == "duplicate_id":
        first["id"] = "intro"
    elif edit == "format":
        updated["nbformat_minor"] = 4
    path = "notebooks/another.ipynb" if edit == "new_notebook" else "notebooks/demo.ipynb"
    write_notebook(repo, updated, path)
    malformed_or_unsupported = {
        "raw_cell", "unknown_field", "invalid_output", "duplicate_id", "format",
    }
    assert decide_push(repo, base, commit(repo)).run_full is (edit in malformed_or_unsupported)


@pytest.mark.parametrize("data", [
    b"{",
    b"\xff",
    b'{"nbformat":4,"nbformat":4,"metadata":{},"cells":[],"nbformat_minor":5}',
    b'{"nbformat":4,"metadata":{"x":NaN},"cells":[],"nbformat_minor":5}',
    b'{"nbformat":4,"metadata":{"x":1e9999},"cells":[],"nbformat_minor":5}',
])
def test_unreadable_notebook_requires_full(repository, data):
    repo, base = repository
    write(repo, "notebooks/demo.ipynb", data)
    assert decide_push(repo, base, commit(repo)).run_full


@pytest.mark.parametrize("kind", ["delete", "rename", "execute", "symlink", "binary", "fake_raster", "path"])
def test_file_deletion_rename_mode_and_unreadable_prose_require_full(repository, kind):
    repo, base = repository
    target = repo / "docs/guide.md"
    if kind == "delete":
        target.unlink()
    elif kind == "rename":
        target.rename(repo / "docs/renamed.md")
    elif kind == "execute":
        target.chmod(0o755)
    elif kind == "symlink":
        target.unlink()
        target.symlink_to("../README.md")
    elif kind == "binary":
        target.write_bytes(b"not text\x00")
    elif kind == "fake_raster":
        write(repo, "docs/image.png", b"not a raster")
    elif kind == "path":
        write(repo, "docs/new\nline.md", "unusual filename")
    assert decide_push(repo, base, commit(repo)).run_full


def test_manual_and_unavailable_or_untrusted_event_requires_full(repository):
    repo, base = repository
    write(repo, "README.md", "# Updated")
    head = commit(repo)
    invalid = [
        push_event("0" * 40, head, created=True),
        push_event("f" * 40, head),
        push_event(base, head, forced=True),
        push_event(base, head, deleted=True),
        push_event(base, head, ref="refs/tags/v1"),
        push_event(base, base),
        {"before": base, "after": head},
        push_event(base, head, before="main"),
    ]
    for event in invalid:
        assert classify(repo, event_name="push", event=event, checkout_sha=head).run_full
    assert classify(repo, event_name="push", event=push_event(base, head), checkout_sha=base).run_full
    assert classify(repo, event_name="workflow_dispatch", event={}, checkout_sha="").run_full
    assert classify(repo, event_name="unknown", event={}, checkout_sha="").run_full


def merge_pr(repo, initial, *, change_head, change_base=None):
    git(repo, "checkout", "-b", "feature", initial)
    change_head()
    head = commit(repo, "PR change")
    git(repo, "checkout", "main")
    base = initial
    if change_base is not None:
        change_base()
        base = commit(repo, "base branch moves")
    git(repo, "merge", "--no-ff", "feature", "-m", "test PR merge ref")
    merge = git(repo, "rev-parse", "HEAD")
    event = {"pull_request": {"base": {"sha": base}, "head": {"sha": head}}}
    return base, head, merge, event


@pytest.mark.parametrize("changed_code", [False, True])
def test_exact_pr_head_and_merge_ref(repository, changed_code):
    repo, initial = repository
    path = "src/example.py" if changed_code else "docs/guide.md"
    base, head, merge, event = merge_pr(
        repo, initial, change_head=lambda: write(repo, path, "PR change"))
    decision = classify(repo, event_name="pull_request", event=event, checkout_sha=merge)
    assert decision.run_full is changed_code
    # Even a docs-only head cannot stand in for the actual tested merge.
    assert classify(repo, event_name="pull_request", event=event, checkout_sha=head).run_full
    wrong = {"pull_request": {"base": {"sha": head}, "head": {"sha": base}}}
    assert classify(repo, event_name="pull_request", event=wrong, checkout_sha=merge).run_full


def test_stale_pr_notebook_contribution_and_exact_merge_can_skip(repository):
    repo, initial = repository
    base, head, merge, event = merge_pr(
        repo, initial,
        change_head=lambda: write_notebook(repo, notebook(), path="notebooks/new.ipynb"),
        change_base=lambda: write(repo, "src/example.py", "VALUE = 5\n"))
    # Branch contribution and actual tested merge introduce no engine changes.
    assert not classify(repo, event_name="pull_request", event=event, checkout_sha=merge).run_full


def test_stale_pr_engine_contribution_still_requires_full(repository):
    repo, initial = repository
    _, _, merge, event = merge_pr(
        repo, initial,
        change_head=lambda: write(repo, "src/example.py", "VALUE = 9\n"),
        change_base=lambda: write(repo, "docs/guide.md", "Base docs update"),
    )
    assert classify(repo, event_name="pull_request", event=event, checkout_sha=merge).run_full


def workflow_shell() -> str:
    # Extract the actual scalar shell block without a new PyYAML dependency
    # in the project's standard test extra. YAML itself is independently
    # parsed in the workflow's local review.
    text = (PROJECT / ".github/workflows/ci.yml").read_text()
    after_scope = text.split("        id: scope\n", maxsplit=1)[1]
    body = after_scope.split("        run: |\n", maxsplit=1)[1].split("\n  fast-unit:", maxsplit=1)[0]
    return dedent(body)


def run_scope_shell(tmp_path, repo, event_name, event, checkout_sha, source_outcome="success"):
    payload, output, summary = (tmp_path / name for name in ("event.json", "output", "summary"))
    payload.write_text(json.dumps(event))
    output.write_text("")
    summary.write_text("")
    finished = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", workflow_shell()],
        cwd=repo, env={
            **os.environ, "GITHUB_EVENT_NAME": event_name, "GITHUB_EVENT_PATH": str(payload),
            "GITHUB_SHA": checkout_sha, "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(summary), "RUNNER_TEMP": str(tmp_path),
            "SOURCE_OUTCOME": source_outcome,
        },
        capture_output=True, text=True, check=True,
    )
    assert finished.returncode == 0
    return output.read_text().strip()


def test_workflow_shell_handles_docs_manual_failed_checkout_and_trusted_base(repository, tmp_path):
    repo, base = repository
    write(repo, "README.md", "# Updated")
    head = commit(repo)
    push = push_event(base, head)
    assert run_scope_shell(tmp_path, repo, "push", push, head) == "run_full=false"
    assert run_scope_shell(tmp_path, repo, "push", push, head, "failure") == "run_full=true"
    assert run_scope_shell(tmp_path, repo, "workflow_dispatch", {}, "") == "run_full=true"
    # A proposed classifier edit is a code change. The wrapper must read
    # the exact base's classifier, not the working tree's new script.
    write(repo, "scripts/classify_ci_changes.py", "raise RuntimeError('proposed script must not run')")
    newer = commit(repo)
    assert run_scope_shell(tmp_path, repo, "push", push_event(head, newer), newer) == "run_full=true"


def test_missing_base_classifier_and_exact_pr_shell(repository, tmp_path):
    repo, initial = repository
    _, _, merge, event = merge_pr(
        repo, initial, change_head=lambda: write(repo, "README.md", "# PR prose"))
    assert run_scope_shell(tmp_path, repo, "pull_request", event, merge) == "run_full=false"
    # First introduction of the classifier must do the full suite.
    (repo / "scripts/classify_ci_changes.py").unlink()
    before = commit(repo, "classifier absent")
    write(repo, "scripts/classify_ci_changes.py", CLASSIFIER.read_bytes())
    after = commit(repo, "introduce classifier")
    assert run_scope_shell(tmp_path, repo, "push", push_event(before, after), after) == "run_full=true"


def test_pr_checked_merge_tree_change_is_not_hidden_by_docs_only_head(repository):
    repo, base = repository
    git(repo, "checkout", "-b", "feature", base)
    write(repo, "README.md", "# Docs only")
    head = commit(repo)
    git(repo, "checkout", "main")
    git(repo, "merge", "--no-ff", "--no-commit", "feature")
    # Construct an exact two-parent comparison with an additional code
    # difference in the tested merge tree. Head-only classification would
    # miss this, even though the actual tested commit must include it.
    write(repo, "src/example.py", "VALUE = 9\n")
    merge = commit(repo, "complete comparison tree")
    event = {"pull_request": {"base": {"sha": base}, "head": {"sha": head}}}
    assert classify(repo, event_name="pull_request", event=event, checkout_sha=merge).run_full


def test_valid_notebook_execution_metadata_edit_is_not_executed(repository):
    repo, base = repository
    updated = notebook()
    updated["cells"][1]["metadata"]["execution"]["unknown"] = "not a recognized timing field"
    updated["cells"][1]["source"] = "raise AssertionError('classification never runs this cell')"
    write_notebook(repo, updated)
    assert not decide_push(repo, base, commit(repo)).run_full


def test_unknown_gitlink_not_hidden_by_local_ignore_submodule_config(repository):
    repo, base = repository
    git(repo, "config", "diff.ignoreSubmodules", "all")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{base},docs/dependency.md")
    # The index records a gitlink, not a regular documentation blob.
    git(repo, "commit", "-m", "unknown gitlink")
    head = git(repo, "rev-parse", "HEAD")
    assert decide_push(repo, base, head).run_full


def test_failed_classifier_output_cannot_mark_required_work_noncode(repository, tmp_path):
    repo, _ = repository
    # The shell must not trust any stdout from a failed classifier command,
    # regardless of whether it resembles the safe token.
    write(repo, "scripts/classify_ci_changes.py", "print('non-code')\nraise SystemExit(1)\n")
    before = commit(repo, "failed classifier fixture")
    write(repo, "README.md", "# Prose")
    after = commit(repo)
    assert run_scope_shell(tmp_path, repo, "push", push_event(before, after), after) == "run_full=true"


def test_new_notebook_with_code_skip_ordinary_push(repository, tmp_path):
    repo, base = repository
    updated = notebook()
    updated["cells"][1]["source"] = "new_result = 2"
    write_notebook(repo, updated, path="notebooks/22_new.ipynb")
    head = commit(repo)
    assert not decide_push(repo, base, head).run_full
    assert run_scope_shell(tmp_path, repo, "push", push_event(base, head), head) == "run_full=false"
    # No known pre-update commit for a created branch: continue to run full.
    assert decide_push(repo, "0" * 40, head, created=True).run_full


def test_notebook_only_pr_can_skip_with_trusted_base_policy(repository, tmp_path):
    repo, base = repository
    new = notebook()
    new["cells"][1]["source"] = "new_result = 2"
    _, _, merge, event = merge_pr(
        repo, base, change_head=lambda: write_notebook(
            repo, new, path="notebooks/22_new.ipynb"))
    assert run_scope_shell(tmp_path, repo, "pull_request", event, merge) == "run_full=false"


@pytest.mark.parametrize("bad", ["oversize", "symlink", "executable", "outside", "malformed_new"])
def test_notebook_non_regular_malformed_or_outside_path_requires_full(repository, bad):
    repo, base = repository
    if bad == "oversize":
        updated = notebook()
        updated["cells"][0]["source"] = "a" * (16 * 1024**2)
        write_notebook(repo, updated)
    elif bad == "symlink":
        target = repo / "notebooks/demo.ipynb"
        target.unlink()
        target.symlink_to("../README.md")
    elif bad == "executable":
        (repo / "notebooks/demo.ipynb").chmod(0o755)
    elif bad == "outside":
        write_notebook(repo, notebook(), path="assets/demo.ipynb")
    else:
        write(repo, "notebooks/bad-new.ipynb", "{")
    assert decide_push(repo, base, commit(repo)).run_full


def test_mixed_new_notebook_and_engine_change_requires_full(repository):
    repo, base = repository
    write_notebook(repo, notebook(), path="notebooks/22_new.ipynb")
    write(repo, "src/example.py", "VALUE = 9\n")
    assert decide_push(repo, base, commit(repo)).run_full


def test_notebook_deleted_renamed_or_repaired_invalid_state_requires_full(repository):
    repo, base = repository
    (repo / "notebooks/demo.ipynb").rename(repo / "notebooks/renamed.ipynb")
    renamed = commit(repo)
    assert decide_push(repo, base, renamed).run_full
    write(repo, "notebooks/renamed.ipynb", "{")
    invalid = commit(repo)
    write_notebook(repo, notebook(), path="notebooks/renamed.ipynb")
    assert decide_push(repo, invalid, commit(repo)).run_full


@pytest.mark.parametrize("bad", ["attachment", "mime_data", "execution_count"])
def test_malformed_nested_notebook_layout_requires_full(repository, bad):
    repo, base = repository
    updated = notebook()
    if bad == "attachment":
        updated["cells"][0]["attachments"] = {"figure.png": "not a MIME bundle"}
    elif bad == "mime_data":
        updated["cells"][1]["outputs"] = [{
            "output_type": "display_data",
            "data": {"image/png": {"unexpected": "not text"}},
            "metadata": {},
        }]
    else:
        updated["cells"][1]["execution_count"] = True
    write_notebook(repo, updated)
    assert decide_push(repo, base, commit(repo)).run_full
