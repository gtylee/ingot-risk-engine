"""Strict XML readers for the source-bound ORE collateral request."""
from __future__ import annotations

from datetime import date
import hashlib
import math
from pathlib import Path, PurePosixPath
import re
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.ore_netting_identity import ore_netting_definitions
from ingot.collateral.ore_request_errors import UnsupportedOreCollateralRequest
from ingot.collateral.ore_request_types import NettingSetTerms, _period_days


def _load_xml(path: Path, role: str) -> tuple[Path, ET.Element, str]:
    candidate = Path(path)
    if candidate.is_symlink() or not candidate.is_file():
        raise UnsupportedOreCollateralRequest(f"{role} must be a regular, non-symlink file")
    try:
        raw = candidate.read_bytes()
        root = ET.fromstring(raw)
    except (OSError, ET.ParseError) as exc:
        raise UnsupportedOreCollateralRequest(f"{role} is not readable XML") from exc
    return candidate.resolve(), root, hashlib.sha256(raw).hexdigest()


def _named_parameters(root: ET.Element, path: str, role: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for node in root.findall(path):
        name = (node.get("name") or "").strip()
        value = (node.text or "").strip()
        if not name or name in result:
            raise UnsupportedOreCollateralRequest(f"{role} has an empty or duplicate parameter")
        result[name] = value
    return result


def _analytics(root: ET.Element, role: str) -> dict[str, dict[str, str]]:
    result = {}
    for node in root.findall("./Analytics/Analytic"):
        name = (node.get("type") or "").strip()
        if not name or name in result:
            raise UnsupportedOreCollateralRequest(f"{role} has an empty or duplicate analytic type")
        result[name] = _named_parameters(node, "./Parameter", f"{role} Analytics/{name}")
    return result


def _required_text(root: ET.Element, path: str, role: str) -> str:
    values = root.findall(path)
    if len(values) != 1 or not (values[0].text or "").strip():
        raise UnsupportedOreCollateralRequest(f"{role} must be present exactly once")
    return (values[0].text or "").strip()


def _parse_date(value: str, role: str) -> date:
    try:
        result = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise UnsupportedOreCollateralRequest(f"{role} must be ISO YYYY-MM-DD") from exc
    return result


def _yes_no(value: str, role: str) -> bool:
    if value == "Y":
        return True
    if value == "N":
        return False
    raise UnsupportedOreCollateralRequest(f"{role} must be Y or N")


def _finite_parameter(parameters: Mapping[str, str], name: str) -> float:
    try:
        value = float(parameters[name])
    except (KeyError, TypeError, ValueError) as exc:
        raise UnsupportedOreCollateralRequest(f"XVA {name} must be numeric") from exc
    if not math.isfinite(value):
        raise UnsupportedOreCollateralRequest(f"XVA {name} must be finite")
    return value


def _plain_filename(value: str, role: str) -> str:
    path = PurePosixPath(value)
    if not value or path.name != value or value in {".", ".."}:
        raise UnsupportedOreCollateralRequest(f"{role} must be a plain filename")
    return value


def _resolve_plain_input_reference(root: Path, value: str, role: str) -> Path:
    name = _plain_filename(value, role)
    return Path(root) / name


def _relative_output(value: str, role: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or "\\" in value:
        raise UnsupportedOreCollateralRequest(f"{role} must be a relative POSIX path")
    return path


def _normalize_relative(value: PurePosixPath) -> PurePosixPath:
    parts: list[str] = []
    for part in value.parts:
        if part == ".":
            continue
        if part == "..":
            if not parts:
                raise UnsupportedOreCollateralRequest("output reference escapes its configured root")
            parts.pop()
        else:
            parts.append(part)
    return PurePosixPath(*parts)


def _optional_node(root: ET.Element, name: str, role: str) -> ET.Element | None:
    values = root.findall(f"./{name}")
    if len(values) > 1:
        raise UnsupportedOreCollateralRequest(f"{role} appears more than once")
    return values[0] if values else None


def _default_text(root: ET.Element | None, name: str, role: str, default: str) -> str:
    node = _optional_node(root, name, role) if root is not None else None
    if node is None:
        return default
    if node.attrib or len(node):
        raise UnsupportedOreCollateralRequest(f"{role} must be text")
    # ORE's XML reader returns its default for an explicitly empty node.
    return (node.text or "").strip() or default


def _amount(root: ET.Element | None, name: str, role: str, *, nonnegative: bool = True) -> float:
    value = _default_text(root, name, role, "0")
    if re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?", value) is None:
        raise UnsupportedOreCollateralRequest(f"{role} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise UnsupportedOreCollateralRequest(f"{role} must be finite and {'non-negative' if nonnegative else 'valid'}")
    return result


def _parse_netting_sets(root: ET.Element) -> tuple[NettingSetTerms, ...]:
    definitions = ore_netting_definitions(root, error=UnsupportedOreCollateralRequest)
    if not definitions:
        raise UnsupportedOreCollateralRequest("CSA XML must define at least one netting set")
    result = []
    for netting_id, node in definitions.items():
        if _required_text(node, "./ActiveCSAFlag", f"{netting_id} ActiveCSAFlag").lower() != "true":
            raise UnsupportedOreCollateralRequest(f"netting set {netting_id} does not have an active CSA")
        details_nodes = node.findall("./CSADetails")
        if len(details_nodes) != 1:
            raise UnsupportedOreCollateralRequest(f"netting set {netting_id} requires one CSADetails block")
        details = details_nodes[0]
        bilateral = _default_text(details, "Bilateral", f"{netting_id} Bilateral", "Bilateral")
        if bilateral != "Bilateral":
            raise UnsupportedOreCollateralRequest(f"netting set {netting_id} must be bilateral")
        currency = _required_text(details, "./CSACurrency", f"{netting_id} CSACurrency").upper()
        index = _required_text(details, "./Index", f"{netting_id} Index")
        frequency = _optional_node(details, "MarginingFrequency", f"{netting_id} MarginingFrequency")
        call = _default_text(frequency, "CallFrequency", f"{netting_id} CallFrequency", "1D")
        post = _default_text(frequency, "PostFrequency", f"{netting_id} PostFrequency", "1D")
        mpor = _default_text(details, "MarginPeriodOfRisk", f"{netting_id} MarginPeriodOfRisk", "2W")
        mpor_days = _period_days(mpor, f"{netting_id} MarginPeriodOfRisk", allow_zero=True)
        ia = _optional_node(details, "IndependentAmount", f"{netting_id} IndependentAmount")
        ia_type = _default_text(ia, "IndependentAmountType", f"{netting_id} IndependentAmountType", "FIXED")
        currencies = tuple(
            (item.text or "").strip().upper()
            for item in details.findall("./EligibleCollaterals/Currencies/Currency")
            if (item.text or "").strip()
        )
        if not currencies:
            raise UnsupportedOreCollateralRequest(f"netting set {netting_id} needs eligible collateral currencies")
        result.append(NettingSetTerms(
            netting_set_id=netting_id,
            currency=currency,
            remuneration_index=index,
            threshold_pay=_amount(details, "ThresholdPay", f"{netting_id} ThresholdPay"),
            threshold_receive=_amount(details, "ThresholdReceive", f"{netting_id} ThresholdReceive"),
            minimum_transfer_amount_pay=_amount(
                details, "MinimumTransferAmountPay", f"{netting_id} MinimumTransferAmountPay"),
            minimum_transfer_amount_receive=_amount(
                details, "MinimumTransferAmountReceive", f"{netting_id} MinimumTransferAmountReceive"),
            independent_amount_held=_amount(ia, "IndependentAmountHeld",
                                            f"{netting_id} IndependentAmountHeld", nonnegative=False),
            independent_amount_type=ia_type,
            call_frequency=call,
            post_frequency=post,
            margin_period_of_risk=mpor,
            margin_period_days=mpor_days,
            remuneration_spread_pay=_amount(
                details, "CollateralCompoundingSpreadPay", f"{netting_id} CollateralCompoundingSpreadPay",
                nonnegative=False),
            remuneration_spread_receive=_amount(
                details, "CollateralCompoundingSpreadReceive", f"{netting_id} CollateralCompoundingSpreadReceive",
                nonnegative=False),
            eligible_collateral_currencies=currencies,
        ))
    return tuple(result)


def _parse_simulation(root: ET.Element) -> tuple[
    tuple[int, str], str, str, tuple[str, ...], str, int, int,
]:
    if root.tag != "Simulation":
        raise UnsupportedOreCollateralRequest("producer simulation XML root must be Simulation")
    grid_text = _required_text(root, "./Parameters/Grid", "simulation Grid")
    grid_match = re.fullmatch(r"([1-9][0-9]*),\s*([1-9][0-9]*[DWMY])", grid_text)
    if grid_match is None:
        raise UnsupportedOreCollateralRequest("simulation Grid must be count,period")
    calendars_text = _required_text(root, "./Parameters/Calendar", "simulation Calendar")
    calendars = tuple(part.strip().upper() for part in calendars_text.split(",") if part.strip())
    if len(set(calendars)) != len(calendars):
        raise UnsupportedOreCollateralRequest("simulation Calendar entries must be unique")
    sequence = _required_text(root, "./Parameters/Sequence", "simulation Sequence")
    discretization = _required_text(root, "./Parameters/Discretization", "simulation Discretization")
    scenario = _required_text(root, "./Parameters/Scenario", "simulation Scenario")
    try:
        seed = int(_required_text(root, "./Parameters/Seed", "simulation Seed"))
        samples = int(_required_text(root, "./Parameters/Samples", "simulation Samples"))
    except ValueError as exc:
        raise UnsupportedOreCollateralRequest("simulation Seed and Samples must be integers") from exc
    return ((int(grid_match.group(1)), grid_match.group(2).upper()),
            discretization, scenario, calendars, sequence, seed, samples)


__all__ = [
    "_analytics", "_finite_parameter", "_load_xml", "_normalize_relative",
    "_parse_date", "_parse_netting_sets", "_parse_simulation",
    "_plain_filename", "_relative_output", "_resolve_plain_input_reference", "_yes_no",
]
