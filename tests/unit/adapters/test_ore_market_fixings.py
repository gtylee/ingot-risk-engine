from datetime import date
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

    assert read_selected_fixings(_request(source)) == {
        ("EUR-EURIBOR-6M", date(2016, 2, 4)): 0.0123,
        ("USD-LIBOR-3M", date(2016, 2, 5)): -0.004,
    }


def test_missing_fixing_file_resolves_to_empty_mapping(tmp_path: Path) -> None:
    assert read_selected_fixings(_request(tmp_path / "missing.txt")) == {}
    assert read_selected_fixings(_request(None)) == {}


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
