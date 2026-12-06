"""Resolve source FX target and correlation configuration into typed inputs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Protocol
from xml.etree import ElementTree as ET

from ingot.calibration.minimal_setup.fx_fit import FxCalibrationInput, FxOptionMarketTarget


class _SourceFxTarget(Protocol):
    expiry: date
    tenor: str
    gbpeur_spot: float
    strike_atmf: float
    target_eur_per_gbp: float
    date_forward: float
    helper_forward: float


class _SourceFxClosure(Protocol):
    asof: date
    targets: tuple[_SourceFxTarget, ...]
    source_hashes: tuple[tuple[str, str], ...]


def resolve_minimal_setup_fx_calibration_input(
    simulation_input: str | Path,
    source_closure: _SourceFxClosure,
    *,
    domestic_rate_factor: str,
    foreign_rate_factor: str,
    fx_factor: str,
    model_day_counter: str,
    domestic_curve_digest: str,
    foreign_curve_digest: str,
) -> FxCalibrationInput:
    """Bind source premiums and declared correlations without fitting them."""
    path = Path(simulation_input) / "simulation.xml"
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular simulation.xml source is required")
    contents = path.read_bytes()
    hashes = dict(source_closure.source_hashes)
    if hashes.get("simulation.xml") != sha256(contents).hexdigest():
        raise ValueError("FX target source and selected correlation source differ")
    factors = (domestic_rate_factor, foreign_rate_factor, fx_factor)
    if len(set(factors)) != len(factors) or any(not x.strip() for x in factors):
        raise ValueError("three distinct resolved driver factors are required")
    digests = (domestic_curve_digest, foreign_curve_digest)
    if any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
           for value in digests):
        raise ValueError("resolved domestic and foreign curve digests are required")
    root = ET.fromstring(contents)
    node = root.find("./CrossAssetModel/InstantaneousCorrelations")
    if node is None:
        raise ValueError("selected source is missing instantaneous correlations")
    factor_set = set(factors)
    selected: dict[frozenset[str], float] = {}
    for row in node.findall("Correlation"):
        factor1, factor2 = row.attrib.get("factor1"), row.attrib.get("factor2")
        if factor1 not in factor_set or factor2 not in factor_set:
            continue
        pair = frozenset((factor1, factor2))
        if len(pair) != 2 or pair in selected or set(row.attrib) != {"factor1", "factor2"}:
            raise ValueError("duplicate or unsupported selected correlation declaration")
        try:
            value = float((row.text or "").strip())
        except ValueError as exc:
            raise ValueError("invalid selected correlation value") from exc
        if not isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError("selected correlation must be finite and within [-1, 1]")
        selected[pair] = value
    required = (frozenset((factors[0], factors[1])),
                frozenset((factors[0], factors[2])),
                frozenset((factors[1], factors[2])))
    if set(selected) != set(required):
        raise ValueError("source must specify each pair of selected Gaussian drivers exactly once")
    correlations = [
        [1.0, selected[required[0]], selected[required[1]]],
        [selected[required[0]], 1.0, selected[required[2]]],
        [selected[required[1]], selected[required[2]], 1.0],
    ]
    targets = tuple(FxOptionMarketTarget(
        expiry=target.expiry,
        spot=target.gbpeur_spot,
        strike=target.strike_atmf,
        target_price=target.target_eur_per_gbp,
        quote_id=target.tenor,
        expected_forward=target.date_forward,
        call=target.strike_atmf >= target.helper_forward,
    ) for target in source_closure.targets)
    return FxCalibrationInput(
        source_closure.asof, model_day_counter, targets,
        tuple(tuple(row) for row in correlations),
        tuple(source_closure.source_hashes),
        (("domestic", domestic_curve_digest), ("foreign", foreign_curve_digest)),
    )


__all__ = ["resolve_minimal_setup_fx_calibration_input"]
