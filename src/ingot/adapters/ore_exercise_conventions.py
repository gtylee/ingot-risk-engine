"""Source-convention boundary for routes sharing standard QuantLib indices.

An explicit ORE IborIndex or OvernightIndex declaration can change selected
trade, curve-helper and model-calibration schedules. Reject these declarations
until the whole selected dependency graph consumes them consistently; changing
only the trade's index or only the market helper is not sufficient.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_trade_input import (
    _use_at_par_coupons_curves, _use_at_par_coupons_trades,
)
from ingot.errors import UnsupportedInputError


def _bound_xml(path: Path, expected: str, label: str, lane: str):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise UnsupportedInputError(f"selected {lane} {label} source changed")
    return ET.fromstring(raw)


def validate_standard_index_source_files(
    entrypoint: Path, conventions_file: Path, *, entrypoint_sha256: str,
    conventions_sha256: str, lane: str,
) -> None:
    """Guard a raw source graph before using unoverridden index conventions.

    This restriction deliberately includes every explicit index definition
    in the selected conventions document, since curve/helper and calibration
    dependencies can also consume these definitions. Standard defaults remain
    supported. A guard is not proof every declaration affects every trade.
    """
    root = _bound_xml(entrypoint, entrypoint_sha256, "entrypoint", lane)
    setup = root.find("./Setup")
    if setup is None:
        raise UnsupportedInputError(f"{lane} requires ORE Setup")
    if not _use_at_par_coupons_curves(setup):
        raise UnsupportedInputError(f"{lane} does not represent useAtParCouponsCurves=N")
    if not _use_at_par_coupons_trades(setup):
        raise UnsupportedInputError(f"{lane} does not represent useAtParCouponsTrades=N")
    conventions = _bound_xml(conventions_file, conventions_sha256, "conventions", lane)
    validate_standard_index_declarations(conventions,lane=lane)


def validate_standard_index_declarations(conventions_root: ET.Element, *, lane: str) -> None:
    """Reject explicit named index overrides in an already source-bound conventions root."""
    if conventions_root.tag != "Conventions":
        raise UnsupportedInputError(f"{lane} requires a source Conventions root")
    for tag in ("IborIndex", "OvernightIndex"):
        overrides = conventions_root.findall(f"./{tag}")
        if overrides:
            identities = ", ".join((row.findtext("./Id") or "<missing Id>").strip()
                                   for row in overrides)
            raise UnsupportedInputError(
                f"{lane} does not yet propagate explicit {tag} overrides "
                f"through market helpers, calibration and trade pricing: {identities}")


def validate_standard_index_conventions(assembly, *, lane: str) -> None:
    """Apply the same source-bound convention guard to a resolved market assembly."""
    validate_standard_index_source_files(
        assembly.entrypoint, assembly.source_files["conventionsFile"],
        entrypoint_sha256=assembly.source_sha256["oreXml"],
        conventions_sha256=assembly.source_sha256["conventionsFile"], lane=lane,
    )
