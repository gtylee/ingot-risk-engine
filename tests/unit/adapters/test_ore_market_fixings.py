from datetime import date
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from ingot.adapters.ore_market_fixings import read_selected_fixings
from ingot.errors import UnsupportedInputError


def _request(path: Path | None):
    return SimpleNamespace(fixing_data_file=path)


def test_reads_raw_fixings_into_date_keyed_values(tmp_path: Path) -> None:
    source = tmp_path / "fixings.txt"
    source.write_text(
        "# source fixings\n20160204 EUR-EURIBOR-6M 0.0123\n"
        "20160205 USD-LIBOR-3M -0.004\n",
        encoding="utf-8",
    )

    parsed = read_selected_fixings(_request(source))
    assert dict(parsed.fixings) == {
        ("EUR-EURIBOR-6M", date(2016, 2, 4)): 0.0123,
        ("USD-LIBOR-3M", date(2016, 2, 5)): -0.004,
    }
    assert parsed.source_sha256 == sha256(source.read_bytes()).hexdigest()


def test_accepts_ore_iso_fixing_dates(tmp_path: Path) -> None:
    source = tmp_path / "fixings.txt"
    source.write_text("2016-02-05 EUR-EURIBOR-6M 0.000246\n", encoding="utf-8")

    parsed = read_selected_fixings(_request(source))

    assert dict(parsed.fixings) == {("EUR-EURIBOR-6M", date(2016, 2, 5)): 0.000246}


def test_reads_csv_fixings_and_preserves_hash_suffix_in_index_id(tmp_path: Path) -> None:
    source = tmp_path / "fixings.csv"
    source.write_text(
        "# source fixings\n2024-10-06,GENERIC-PortfolioBasket#1,100\n",
        encoding="utf-8",
    )

    parsed = read_selected_fixings(_request(source))

    assert dict(parsed.fixings) == {
        ("GENERIC-PortfolioBasket#1", date(2024, 10, 6)): 100.0,
    }


def test_omitted_fixing_file_has_no_values_or_source_hash() -> None:
    parsed = read_selected_fixings(_request(None))
    assert dict(parsed.fixings) == {}
    assert parsed.source_sha256 is None


def test_configured_missing_fixing_file_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedInputError, match="configured fixing input does not exist"):
        read_selected_fixings(_request(tmp_path / "missing.txt"))


def test_fixing_hash_tracks_changed_raw_bytes(tmp_path: Path) -> None:
    source = tmp_path / "fixings.txt"
    first = b"20160204 EUR-EURIBOR-6M 0.0123\n"
    second = b"20160204 EUR-EURIBOR-6M 0.0124\n"
    source.write_bytes(first)
    parsed_first = read_selected_fixings(_request(source))
    source.write_bytes(second)
    parsed_second = read_selected_fixings(_request(source))

    assert parsed_first.source_sha256 == sha256(first).hexdigest()
    assert parsed_second.source_sha256 == sha256(second).hexdigest()
    assert parsed_first.source_sha256 != parsed_second.source_sha256
    assert parsed_first.fixings[("EUR-EURIBOR-6M", date(2016, 2, 4))] == 0.0123
    assert parsed_second.fixings[("EUR-EURIBOR-6M", date(2016, 2, 4))] == 0.0124


@pytest.mark.parametrize(
    "contents, message",
    [
        ("20160204 EUR-EURIBOR-6M 0.012\n20160204 EUR-EURIBOR-6M 0.013\n", "duplicate fixing"),
        ("20160204 EUR-EURIBOR-6M nan\n", "non-finite fixing"),
        ("not-a-row\n", "invalid fixing record"),
        ("20160230 EUR-EURIBOR-6M 0.012\n", "invalid fixing record"),
    ],
)
def test_invalid_raw_fixings_fail_closed(tmp_path: Path, contents: str, message: str) -> None:
    source = tmp_path / "fixings.txt"
    source.write_text(contents, encoding="utf-8")

    with pytest.raises(UnsupportedInputError, match=message):
        read_selected_fixings(_request(source))


def test_symlinked_fixing_file_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("20160204 EUR-EURIBOR-6M 0.012\n", encoding="utf-8")
    source = tmp_path / "fixings.txt"
    source.symlink_to(target)

    with pytest.raises(UnsupportedInputError, match="regular raw file"):
        read_selected_fixings(_request(source))

def test_dated_ore_selection_keeps_first_eligible_fixing(tmp_path: Path) -> None:
    source = tmp_path / "fixings.txt"
    source.write_text(
        "20160204 EUR-EURIBOR-6M 0.012\n"
        "20160204 EUR-EURIBOR-6M 0.013\n"
        "20160206 EUR-EURIBOR-6M 0.014\n",
        encoding="utf-8",
    )
    request = SimpleNamespace(
        fixing_data_file=source,
        context=SimpleNamespace(asof=date(2016, 2, 5)),
        imply_todays_fixings=False,
    )

    parsed = read_selected_fixings(request)

    assert dict(parsed.fixings) == {("EUR-EURIBOR-6M", date(2016, 2, 4)): 0.012}
    assert parsed.source_sha256 == sha256(source.read_bytes()).hexdigest()


def test_exposure_rejects_empty_typed_selection_without_legacy_fallback(tmp_path: Path) -> None:
    from ingot.adapters.ore_exposure_fixings import load_exposure_fixings

    entrypoint = tmp_path / "ore.xml"
    entrypoint.write_text("<ORE><Setup/></ORE>", encoding="utf-8")
    assembly = SimpleNamespace(
        asof=date(2016, 2, 5),
        entrypoint=entrypoint,
        fixing_selection=None,
        assert_sources_unchanged=lambda: None,
    )
    with pytest.raises(UnsupportedInputError, match="differs from its bound source"):
        load_exposure_fixings(assembly)
