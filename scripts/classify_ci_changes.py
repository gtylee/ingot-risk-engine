#!/usr/bin/env python3
"""Decide whether CI may skip expensive tests from exact Git event trees.

This is a narrow allowlist, not a source-analysis heuristic. Only verified
prose, raster assets, and structurally validated demonstration notebooks
are eligible, including their executable cells. Notebook contents are never
executed here or by the required heavyweight jobs. Every unknown or unavailable
comparison requires the full suite. The workflow executes the classifier
from the event's base revision.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import os
import re
import subprocess
import sys
from typing import Any


_SHA = re.compile(r"[0-9a-f]{40}\Z")
_CELL_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_MAX_BLOB_BYTES = 16 * 1024**2
_MAX_PATHS = 10_000
_RASTER_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


@dataclass(frozen=True, slots=True)
class Decision:
    run_full: bool
    reason: str


class Inconclusive(ValueError):
    """A comparison cannot establish that changes stay in the lightweight allowlist."""


def _git(repo: Path, *args: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", *args], cwd=repo, check=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            env={**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"},
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise Inconclusive(f"Git {args[0]} failed or exact source unavailable") from exc
    return result.stdout


def _sha(value: Any) -> str:
    if type(value) is not str or not _SHA.fullmatch(value) or value == "0" * 40:
        raise Inconclusive("missing or non-comparable exact commit ID")
    return value


def _commit(repo: Path, value: Any) -> str:
    sha = _sha(value)
    if _git(repo, "cat-file", "-t", sha).strip() != b"commit":
        raise Inconclusive("comparison endpoint is not an exact commit")
    return sha


def _object_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise Inconclusive("duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_value):
    raise Inconclusive("non-finite JSON value")


def _finite_float(value: str) -> float:
    result = float(value)
    if not isfinite(result):
        raise Inconclusive("non-finite JSON number")
    return result


def _load_json(data: bytes):
    if len(data) > _MAX_BLOB_BYTES:
        raise Inconclusive("JSON is too large for bounded classification")
    return json.loads(data.decode("utf-8"), object_pairs_hook=_object_pairs,
                      parse_constant=_reject_constant, parse_float=_finite_float)


def _text_source(source) -> str:
    if type(source) is str:
        return source
    if type(source) is list and all(type(line) is str for line in source):
        return "".join(source)
    raise Inconclusive("invalid notebook text source")


def _execution_count(value):
    if value is not None and (type(value) is not int or value < 0):
        raise Inconclusive("invalid notebook execution count")


def _validate_mimebundle(data):
    if type(data) is not dict:
        raise Inconclusive("invalid notebook MIME bundle")
    for kind, value in data.items():
        # JSON MIME types may carry any JSON value; the other standard
        # notebook representations are strings (possibly split in lines).
        if not re.fullmatch(r"application/(.*\+)?json", kind):
            _text_source(value)


def _validate_outputs(outputs):
    if type(outputs) is not list:
        raise Inconclusive("invalid notebook outputs")
    for output in outputs:
        if type(output) is not dict:
            raise Inconclusive("invalid notebook output")
        kind = output.get("output_type")
        if kind == "stream":
            if set(output) != {"output_type", "name", "text"} or output["name"] not in {"stdout", "stderr"}:
                raise Inconclusive("unknown notebook stream layout")
            _text_source(output["text"])
        elif kind in {"display_data", "execute_result"}:
            fields = {"output_type", "data", "metadata"}
            if kind == "execute_result":
                fields.add("execution_count")
                _execution_count(output.get("execution_count"))
            if (set(output) != fields or type(output["data"]) is not dict
                    or type(output["metadata"]) is not dict):
                raise Inconclusive("unknown notebook display layout")
            _validate_mimebundle(output["data"])
        elif kind == "error":
            if (set(output) != {"output_type", "ename", "evalue", "traceback"}
                    or type(output["ename"]) is not str or type(output["evalue"]) is not str
                    or type(output["traceback"]) is not list
                    or any(type(line) is not str for line in output["traceback"])):
                raise Inconclusive("unknown notebook error layout")
        else:
            raise Inconclusive("unknown notebook output type")


def _validate_notebook(data: bytes) -> None:
    """Bounded structural inspection only; never import or execute cells.

    The repository's version 4.5 markdown/code notebooks are teaching
    artifacts, not the engine/test suite. Code, ordering, IDs, metadata and
    outputs may change, provided both blobs satisfy this structural policy.
    Unsupported versions, layouts or malformed JSON fail closed.
    """
    notebook = _load_json(data)
    if (type(notebook) is not dict
            or set(notebook) != {"nbformat", "nbformat_minor", "metadata", "cells"}
            or type(notebook["nbformat"]) is not int or notebook["nbformat"] != 4
            or type(notebook["nbformat_minor"]) is not int or notebook["nbformat_minor"] != 5
            or type(notebook["metadata"]) is not dict or type(notebook["cells"]) is not list):
        raise Inconclusive("unsupported or unreadable notebook structure")
    ids = set()
    base_fields = {"cell_type", "id", "metadata", "source"}
    for cell in notebook["cells"]:
        if (type(cell) is not dict or not base_fields <= set(cell)
                or type(cell["id"]) is not str or not _CELL_ID.fullmatch(cell["id"])
                or cell["id"] in ids or type(cell["metadata"]) is not dict):
            raise Inconclusive("invalid notebook cell identity or metadata")
        ids.add(cell["id"])
        _text_source(cell["source"])
        kind = cell["cell_type"]
        if kind == "markdown":
            if (not set(cell) <= base_fields | {"attachments"}
                    or ("attachments" in cell and type(cell["attachments"]) is not dict)):
                raise Inconclusive("unsupported markdown cell layout")
            for attachment in cell.get("attachments", {}).values():
                _validate_mimebundle(attachment)
            continue
        if kind != "code" or set(cell) != base_fields | {"execution_count", "outputs"}:
            # Raw/unknown cell layouts are outside this explicit schema.
            raise Inconclusive("unsupported notebook cell type or layout")
        _execution_count(cell["execution_count"])
        _validate_outputs(cell["outputs"])


def _blob(repo: Path, oid: str) -> bytes:
    _sha(oid)
    size = int(_git(repo, "cat-file", "-s", oid).strip())
    if size < 0 or size > _MAX_BLOB_BYTES:
        raise Inconclusive("blob is too large for bounded classification")
    data = _git(repo, "cat-file", "blob", oid)
    if len(data) != size:
        raise Inconclusive("Git blob size differs")
    return data


def _prose(data: bytes) -> bool:
    text = data.decode("utf-8")
    return all(ord(char) >= 32 or char in "\n\r\t" for char in text)


def _raster(data: bytes, suffix: str) -> bool:
    """Recognize bounded ordinary raster asset headers; unknown types run CI."""
    if suffix == ".png":
        return len(data) >= 33 and data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR"
    if suffix in {".jpg", ".jpeg"}:
        return len(data) >= 4 and data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9")
    if suffix == ".gif":
        return len(data) >= 14 and data[:6] in {b"GIF87a", b"GIF89a"} and data[-1:] == b";"
    return (len(data) >= 20 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"
            and int.from_bytes(data[4:8], "little") + 8 == len(data))


def _allowed_change(repo: Path, header: bytes, raw_path: bytes) -> bool:
    # Raw NUL-delimited Git status includes exact old/new file mode and
    # blob identities. Renames are intentionally reported as delete + add.
    fields = header.decode("ascii").split()
    if len(fields) != 5 or not fields[0].startswith(":"):
        raise Inconclusive("unreadable raw Git diff record")
    old_mode, new_mode, before, after, status = fields
    old_mode = old_mode[1:]
    if ((status, old_mode, new_mode) not in {
            ("M", "100644", "100644"), ("A", "000000", "100644")}):
        return False
    path = raw_path.decode("utf-8")
    if (not path or any(ord(char) < 32 or ord(char) == 127 for char in path)
            or path.startswith("/") or any(part in {"", ".", ".."} for part in path.split("/"))):
        return False
    parts = PurePosixPath(path).parts
    suffix = PurePosixPath(path).suffix.lower()
    documentation = path in {"README.md", "notebooks/README.md"} or (
        len(parts) > 1 and parts[0] == "docs" and suffix == ".md")
    raster = (len(parts) > 1 and parts[0] in {"docs", "notebooks", "assets"}
              and suffix in _RASTER_SUFFIXES)
    notebook = len(parts) > 1 and parts[0] == "notebooks" and suffix == ".ipynb"
    # Unknown paths, code, configuration, fixtures and other data are not
    # allowlisted. Demonstration notebooks may be new or modified, but are
    # never executed by this classifier.
    if not (documentation or raster or notebook):
        return False
    previous = () if status == "A" else (_blob(repo, before),)
    current = _blob(repo, after)
    if documentation:
        return all(_prose(data) for data in (*previous, current))
    if raster:
        return all(_raster(data, suffix) for data in (*previous, current))
    for data in (*previous, current):
        _validate_notebook(data)
    return True


def _lightweight_tree_diff(repo: Path, base: str, head: str) -> tuple[bool, int]:
    raw = _git(repo, "diff", "--raw", "-z", "--no-abbrev", "--no-renames",
               "--no-ext-diff", "--no-textconv", "--ignore-submodules=none",
               "--no-relative", base, head, "--")
    if not raw:
        return True, 0
    if not raw.endswith(b"\0"):
        raise Inconclusive("unterminated raw Git diff")
    records = raw[:-1].split(b"\0")
    if len(records) % 2 or len(records) // 2 > _MAX_PATHS:
        raise Inconclusive("unreadable or excessive Git diff records")
    count = len(records) // 2
    for header, path in zip(records[::2], records[1::2], strict=True):
        if not _allowed_change(repo, header, path):
            return False, count
    return True, count


def classify(repo: Path, *, event_name: str, event: dict, checkout_sha: str) -> Decision:
    """Fail closed on missing objects, invalid event details or non-allowlisted changes."""
    try:
        if event_name not in {"push", "pull_request"}:
            return Decision(True, "manual or unsupported event requires the full suite")
        if type(event) is not dict:
            raise Inconclusive("invalid event payload")
        checkout = _commit(repo, checkout_sha)
        if _git(repo, "rev-parse", "--verify", "HEAD").strip().decode("ascii") != checkout:
            raise Inconclusive("checkout is not the exact event commit")
        if event_name == "push":
            if (any(event.get(flag) is not False for flag in ("created", "deleted", "forced"))
                    or type(event.get("ref")) is not str
                    or not event["ref"].startswith("refs/heads/")):
                raise Inconclusive("new/deleted/forced branch or non-branch push")
            base, head = _commit(repo, event["before"]), _commit(repo, event["after"])
            if head != checkout:
                raise Inconclusive("push checkout differs from event after commit")
            # A non-ancestor or unavailable history is not a normal update.
            _git(repo, "merge-base", "--is-ancestor", base, head)
            comparisons = ((base, head),)
        else:
            pr = event["pull_request"]
            base = _commit(repo, pr["base"]["sha"])
            head = _commit(repo, pr["head"]["sha"])
            # The actual tested merge commit must contain exactly these
            # event parents in the expected order. Compare the PR contribution
            # from its unique merge-base, then the actual tested merge tree
            # against the event's exact base. The latter catches merge-time
            # changes; the former avoids treating pre-existing base engine
            # changes absent from a stale head as PR-introduced changes.
            body = _git(repo, "cat-file", "-p", checkout).split(b"\n\n", 1)[0]
            parents = tuple(line[7:].decode("ascii") for line in body.splitlines()
                            if line.startswith(b"parent "))
            if parents != (base, head):
                raise Inconclusive("PR checkout does not bind exact event base/head parents")
            common = _git(repo, "merge-base", "--all", base, head).splitlines()
            if len(common) != 1:
                raise Inconclusive("PR requires one exact common ancestor")
            ancestor = _commit(repo, common[0].decode("ascii"))
            comparisons = ((ancestor, head), (base, checkout))
        checked = []
        for base, head in comparisons:
            allowed, count = _lightweight_tree_diff(repo, base, head)
            if not allowed:
                return Decision(True, "comparison contains engine, unknown, or non-allowlisted changes")
            checked.append(count)
        return Decision(False, f"verified documentation/notebook/asset changes in exact Git trees ({checked} paths)")
    except Inconclusive as error:
        return Decision(True, str(error))
    except (KeyError, TypeError, ValueError, UnicodeError,
            OverflowError, RecursionError, OSError):
        return Decision(True, "comparison unavailable, malformed, or not safely classifiable")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-name", required=True)
    parser.add_argument("--event-path", required=True, type=Path)
    parser.add_argument("--checkout-sha", required=True)
    parser.add_argument("--repo", default=Path.cwd(), type=Path)
    args = parser.parse_args(argv)
    try:
        # Manual runs do not require an event file or any Git source.
        event = {} if args.event_name == "workflow_dispatch" else _load_json(args.event_path.read_bytes())
        decision = classify(args.repo, event_name=args.event_name, event=event,
                            checkout_sha=args.checkout_sha)
    except (Inconclusive, OSError, TypeError, ValueError, UnicodeError,
            OverflowError, RecursionError):
        decision = Decision(True, "event unreadable; full suite required")
    print(decision.reason, file=sys.stderr)
    # The workflow accepts only this exact token and defaults to full on
    # missing output, nonzero exit, or any other stdout.
    print("full" if decision.run_full else "non-code")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
