from hashlib import sha256

import pytest

from ingot.adapters.source_binding import BoundSourceFile, bind_source_file


def test_binding_retains_resolved_file_exact_bytes_and_digest(tmp_path):
    first = tmp_path / "market-a.xml"
    second = tmp_path / "renamed-market.xml"
    contents = b"<TodaysMarket><Configuration id='default'/></TodaysMarket>\n"
    first.write_bytes(contents)
    first.rename(second)

    bound = bind_source_file(second, "market configuration")

    assert bound.path == second.resolve()
    assert bound.contents == contents
    assert bound.sha256 == sha256(contents).hexdigest()
    second.write_bytes(contents + b"<!-- changed -->\n")
    changed = bind_source_file(second, "market configuration")
    assert changed.sha256 != bound.sha256


def test_binding_rejects_missing_directory_and_symlink(tmp_path):
    with pytest.raises(ValueError, match="regular raw file"):
        bind_source_file(tmp_path / "missing.xml", "source")
    folder = tmp_path / "folder"
    folder.mkdir()
    with pytest.raises(ValueError, match="regular raw file"):
        bind_source_file(folder, "source")
    source = tmp_path / "source.xml"
    source.write_text("<root/>")
    alias = tmp_path / "alias.xml"
    try:
        alias.symlink_to(source)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError, match="regular raw file"):
        bind_source_file(alias, "source")


def test_bound_source_digest_cannot_disagree_with_bytes(tmp_path):
    path = tmp_path / "source.xml"
    path.write_text("<root/>")
    with pytest.raises(ValueError, match="inconsistent"):
        BoundSourceFile(path.resolve(), b"different", "0" * 64)
