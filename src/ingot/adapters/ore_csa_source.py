"""Bind a local CSA filename to the selected ORE Setup input directory."""
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_exposure_source import resolve_exposure_input_directory
from ingot.adapters.ore_run_paths import OreRunPaths
from ingot.adapters.source_binding import BoundSourceFile, bind_source_file
from ingot.collateral.ore_request_types import NettingSetTerms, OpeningCollateralBalance
from ingot.errors import UnsupportedInputError


def bind_ore_csa_source(
    entrypoint: Path, root: ET.Element, filename: str | None, *,
    paths: OreRunPaths | None = None, label: str = "selected CSA source",
) -> BoundSourceFile:
    """Read the exact configured regular file; never fall back beside ore.xml."""
    if (not filename or filename in {".", ".."} or Path(filename).name != filename
            or "\\" in filename):
        raise UnsupportedInputError(f"{label} requires an explicit local CSA file")
    try:
        input_dir = resolve_exposure_input_directory(entrypoint, root, paths=paths)
        bound = bind_source_file(input_dir / filename, f"{label} under configured Setup inputPath")
    except ValueError as exc:
        raise UnsupportedInputError(str(exc)) from exc
    if bound.path.parent != input_dir:
        raise UnsupportedInputError(f"{label} must resolve under configured Setup inputPath")
    return bound


def read_opening_balances(source: BoundSourceFile, active_terms: Mapping[str, NettingSetTerms],
                           currency: str, *, allow_foreign: bool = False,
                           allow_initial_margin: bool = False) -> dict[str, OpeningCollateralBalance]:
    try:
        root = ET.fromstring(source.contents)
    except ET.ParseError as exc:
        raise UnsupportedInputError("opening collateral source is not readable XML") from exc
    if root.tag != "CollateralBalances" or root.attrib or not len(root):
        raise UnsupportedInputError("opening collateral requires nonempty CollateralBalances XML")
    balances = {}
    for row in root:
        fields = {field.tag: (field.text or "").strip() for field in row}
        if (row.tag != "CollateralBalance" or row.attrib
                or len(row) != 4 or any(field.attrib or len(field) for field in row)
                or set(fields) != {"NettingSetId", "Currency", "InitialMargin", "VariationMargin"}):
            raise UnsupportedInputError("opening collateral requires one explicit VM and IM per row")
        net = fields["NettingSetId"]
        terms = active_terms.get(net)
        if (net in balances or terms is None or terms.currency != fields["Currency"]
                or (not allow_foreign and currency != terms.currency)):
            raise UnsupportedInputError(
                "opening collateral currency must match its unique active CSA netting set")
        try:
            im, vm = float(fields["InitialMargin"]), float(fields["VariationMargin"])
            if im != 0. and not allow_initial_margin:
                raise ValueError("nonzero IM")
            balances[net] = OpeningCollateralBalance(net, terms.currency, vm, im)
        except ValueError as exc:
            raise UnsupportedInputError("opening collateral requires finite VM and supported IM") from exc
    return balances


def assert_opening_balances_unchanged(source: BoundSourceFile | None) -> None:
    if source is not None and (
            source.path.is_symlink() or not source.path.is_file() or source.path.read_bytes() != source.contents):
        raise UnsupportedInputError("opening collateral source changed during calculation")
