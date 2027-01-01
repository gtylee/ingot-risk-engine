from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from ingot.adapters.fixing_data_file_list import read_fixing_data_file_list
from ingot.adapters.ore_fixing_selection import select_bound_fixing_sources
from ingot.adapters.source_binding import bind_source_file
from ingot.errors import UnsupportedInputError


def _select(paths: tuple[Path, ...], *, asof=date(2024, 1, 10), imply=False, cutoff=None):
    sources = tuple(bind_source_file(path, "fixing input") for path in paths)
    return select_bound_fixing_sources(sources, asof=asof, imply_today=imply, cutoff=cutoff)


def test_fixing_list_preserves_order_hashes_and_native_first_duplicate(tmp_path: Path) -> None:
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("2024-01-09 IDX 0.01\n2024-01-10 TODAY 0.02\n2024-01-11 FUTURE 0.03\n")
    b.write_text("2024-01-09 IDX 0.09\n2024-01-10 TODAY 0.08\n2024-01-11 FUTURE 0.07\n")
    manifest = read_fixing_data_file_list(" a.txt ; b.txt ", tmp_path)
    assert manifest.paths == (a, b)
    assert manifest.sha256 == tuple(sha256(p.read_bytes()).hexdigest() for p in (a, b))
    selected = _select(manifest.paths)
    assert dict(selected.fixings) == {
        ("IDX", date(2024, 1, 9)): 0.01, ("TODAY", date(2024, 1, 10)): 0.02}
    assert selected.observations[0].value == 0.01
    assert selected.source_paths == manifest.paths
    assert selected.source_hashes == manifest.sha256
    reverse = _select((b, a))
    assert reverse.fixings[("IDX", date(2024, 1, 9))] == 0.09


def test_fixing_list_asof_policy_today_and_cutoff_are_unchanged(tmp_path: Path) -> None:
    source = tmp_path / "fixings.txt"
    source.write_text("2024-01-09 PAST 1\n2024-01-10 TODAY 2\n2024-01-11 FUTURE 3\n")
    assert set(_select((source,)).fixings) == {
        ("PAST", date(2024, 1, 9)), ("TODAY", date(2024, 1, 10))}
    assert set(_select((source,), imply=True).fixings) == {("PAST", date(2024, 1, 9))}
    cut = _select((source,), cutoff=date(2024, 1, 11))
    assert ("FUTURE", date(2024, 1, 11)) in cut.admitted_raw_fixings
    assert ("FUTURE", date(2024, 1, 11)) not in cut.fixings


def test_fixing_list_rejects_empty_missing_symlink_and_malformed_later_source(tmp_path: Path) -> None:
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("2024-01-09 IDX 0.01\n")
    b.write_text("2024-01-09 IDX broken\n")
    with pytest.raises(ValueError, match="empty file-list"):
        read_fixing_data_file_list("a.txt;;b.txt", tmp_path)
    with pytest.raises(UnsupportedInputError, match="invalid fixing record"):
        _select((a, b))
    with pytest.raises(FileNotFoundError):
        read_fixing_data_file_list("a.txt;missing.txt", tmp_path)
    link = tmp_path / "link.txt"
    link.symlink_to(a)
    with pytest.raises(ValueError, match="regular raw file"):
        read_fixing_data_file_list("link.txt", tmp_path)


def test_fixing_selection_detects_mutation_of_later_source(tmp_path: Path) -> None:
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("2024-01-09 IDX 0.01\n")
    b.write_text("2024-01-08 IDX 0.02\n")
    selected = _select((a, b))
    assert selected.source_is_unchanged()
    import os
    from ingot.adapters.ore_fixing_selection import applicable_fixings_for_index

    stat = b.stat()
    b.write_text("2024-01-08 IDX 0.03\n")
    os.utime(b, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert b.stat().st_size == stat.st_size
    assert not selected.source_is_unchanged()
    with pytest.raises(UnsupportedInputError, match="changed"):
        applicable_fixings_for_index(selected, "idx")
    assert applicable_fixings_for_index(_select((a, b)), "idx")[date(2024, 1, 8)] == 0.03


def test_projected_history_checks_aliases_cutoff_and_later_bytes(tmp_path: Path):
    import os
    from ingot.adapters.ore_fixing_selection import applicable_fixings_for_index
    from ingot.market_builders.helper_fixings import selected_index_fixings

    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("2024-01-09 Idx 1\n2024-01-11 IDX 3\n")
    b.write_text("2024-01-09 IDX 1\n2024-01-10 idx 2\n")
    bound = _select((a, b), cutoff=date(2024, 1, 11))
    assert len(bound.admitted_raw_fixings) == 4
    expected = {date(2024, 1, 9): 1, date(2024, 1, 10): 2}
    assert applicable_fixings_for_index(bound, "idx") == expected
    assert {d.to_date(): v for d, v in selected_index_fixings(bound, "IDX").items()} == expected
    stat = b.stat()
    b.write_text(b.read_text().replace("IDX 1", "IDX 9"))
    os.utime(b, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert stat.st_size == b.stat().st_size
    changed = _select((a, b))
    for project in (applicable_fixings_for_index, selected_index_fixings):
        with pytest.raises(UnsupportedInputError, match="changed after request binding"):
            project(bound, "Idx")
        with pytest.raises(UnsupportedInputError, match="conflicting fixing aliases"):
            project(changed, "Idx")
