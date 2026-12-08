"""Fail-closed source convention boundary for observation exercise pricing.

The bounded exercise lane currently shares cross-asset calibration, underlying
cashflow compilation and direct pricing on standard QuantLib index conventions.
An explicit ORE IborIndex definition could alter any of the selected trade,
curve-helper, or calibration-index schedules. Until the whole dependency closure
consumes selected overrides, changing just the trade index is not sufficient.
"""
from __future__ import annotations

from hashlib import sha256
from xml.etree import ElementTree as ET

from ingot.adapters.ore_trade_input import (
    _use_at_par_coupons_curves, _use_at_par_coupons_trades,
)
from ingot.errors import UnsupportedInputError


def _bound_xml(path, expected: str, label: str):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise UnsupportedInputError(f"selected exercise {label} source changed")
    return ET.fromstring(raw)


def validate_exercise_source_conventions(assembly) -> None:
    """Reject unrepresented convention changes before computing exercise marks.

    The restriction deliberately covers all explicit IborIndex declarations in
    the selected conventions file: curve/helper and swaption-coterminal
    dependency ownership is not yet closed for such overrides. This is a
    capability exclusion, not a claim that an arbitrary override affects every
    trade. Unchanged source defaults remain supported.
    """
    root = _bound_xml(assembly.entrypoint, assembly.source_sha256["oreXml"], "entrypoint")
    setup = root.find("./Setup")
    if setup is None:
        raise UnsupportedInputError("exercise source requires ORE Setup")
    if not _use_at_par_coupons_curves(setup):
        raise UnsupportedInputError("exercise lane does not represent useAtParCouponsCurves=N")
    if not _use_at_par_coupons_trades(setup):
        raise UnsupportedInputError("exercise lane does not represent useAtParCouponsTrades=N")
    conventions = _bound_xml(assembly.source_files["conventionsFile"],
                             assembly.source_sha256["conventionsFile"], "conventions")
    if conventions.tag != "Conventions":
        raise UnsupportedInputError("exercise lane requires a source Conventions root")
    overrides = conventions.findall("./IborIndex")
    if overrides:
        identities = ", ".join((row.findtext("./Id") or "<missing Id>").strip()
                               for row in overrides)
        raise UnsupportedInputError(
            "exercise lane does not yet propagate explicit IborIndex overrides "
            f"through market helpers, calibration and trade pricing: {identities}")
