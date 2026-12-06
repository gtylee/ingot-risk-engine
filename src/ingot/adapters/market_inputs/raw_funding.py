"""Raw quote adapter for explicitly declared funding curve roles."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
from typing import Sequence
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.errors import UnsupportedInputError
from ingot.market_types import BuiltMarket
from ingot.adapters.market_inputs.direct_zero import (
    _business_day, _calendar, _day_counter, _period, _ql_convention,
    _zero_convention,
)
from ingot.market.views import build_model_clock_discount_views
from ingot.funding.zero_curve import (
    DirectZeroCurveSpec, ZeroRatePillar, build_direct_zero_curve,
)


@dataclass(frozen=True, slots=True)
class FundingCurveRole:
    """Explicit semantic name, currency and quote family for one raw curve."""
    name: str
    currency: str
    quote_family: str
    convention_id: str
    curve_day_counter: str
    extrapolate: bool = True

    def __post_init__(self) -> None:
        for label in ("name", "quote_family", "convention_id", "curve_day_counter"):
            value = getattr(self, label)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"funding role {label} must be nonempty")
        if (not isinstance(self.currency, str) or len(self.currency.strip()) != 3
                or not self.currency.strip().isalpha()):
            raise ValueError("funding role currency must be explicit")
        if not isinstance(self.extrapolate, bool):
            raise ValueError("funding extrapolation choice must be boolean")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "currency", self.currency.strip().upper())
        object.__setattr__(self, "quote_family", self.quote_family.strip())
        object.__setattr__(self, "convention_id", self.convention_id.strip())


def _regular(path: str | Path, label: str) -> tuple[Path, bytes]:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise UnsupportedInputError(f"{label} must be a regular source file")
    return source, source.read_bytes()


def _selected_convention(data: bytes, identifier: str):
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise UnsupportedInputError("invalid funding conventions XML") from exc
    found = [node for node in root.findall("./Zero")
             if (node.findtext("./Id") or "").strip() == identifier]
    if len(found) != 1:
        raise UnsupportedInputError(f"exactly one zero convention {identifier!r} is required")
    node = found[0]
    try:
        return _zero_convention(root, identifier)
    except (ValueError, KeyError) as exc:
        raise UnsupportedInputError(f"invalid zero convention {identifier!r}") from exc


def _quotes(data: bytes, asof: date, role: FundingCurveRole,
            day_counter_name: str) -> tuple[ZeroRatePillar, ...]:
    pattern = re.compile(
        rf"ZERO/RATE/{re.escape(role.currency)}/{re.escape(role.quote_family)}/"
        rf"{re.escape(day_counter_name)}/([1-9][0-9]*[DWMY])")
    selected: dict[str, tuple[ql.Period, float]] = {}
    for line in data.decode("utf-8").splitlines():
        parts = line.partition("#")[0].split()
        if not parts:
            continue
        if len(parts) != 3:
            raise UnsupportedInputError("market quote row must contain date, key, and value")
        day, quote_id, raw = parts
        match = pattern.fullmatch(quote_id)
        if match is None:
            continue
        if day != asof.strftime("%Y%m%d") or match[1] in selected:
            raise UnsupportedInputError(f"wrong-dated or duplicate funding quote {quote_id!r}")
        try:
            value = float(raw)
            tenor = _period(match[1])
        except (ValueError, OverflowError) as exc:
            raise UnsupportedInputError(f"invalid funding quote {quote_id!r}") from exc
        if not isfinite(value):
            raise UnsupportedInputError(f"nonfinite funding quote {quote_id!r}")
        selected[match[1]] = (tenor, value)
    if len(selected) < 2:
        raise UnsupportedInputError(
            f"funding role {role.name!r} needs at least two explicitly quoted pillars")
    return tuple(ZeroRatePillar(tenor, rate) for _, (tenor, rate) in
                 sorted(selected.items(), key=lambda item: item[1][0].length()))


def build_raw_funding_views(*, asof: date, quote_file: str | Path,
                            conventions_file: str | Path, dates: Sequence[date],
                            roles: Sequence[FundingCurveRole]):
    """Build per-role raw zero curves from explicit roles and ORE conventions."""
    if isinstance(asof, datetime) or not isinstance(asof, date):
        raise ValueError("funding asof must be a calendar date")
    role_specs = tuple(roles)
    if (not role_specs or any(not isinstance(role, FundingCurveRole) for role in role_specs)
            or len({role.name for role in role_specs}) != len(role_specs)):
        raise ValueError("unique typed funding roles are required")
    event_dates = tuple(dates)
    if (not event_dates or any(isinstance(day, datetime) or not isinstance(day, date)
                               or day < asof for day in event_dates)):
        raise ValueError("funding view dates must be dates on or after asof")
    _, quote_bytes = _regular(quote_file, "funding quote source")
    _, convention_bytes = _regular(conventions_file, "conventions source")
    views = {}
    digests = {}
    tenor_sets = []
    for role in role_specs:
        zero = _selected_convention(convention_bytes, role.convention_id)
        if zero.identifier != role.convention_id:
            raise UnsupportedInputError("funding convention identity differs from selected role")
        pillars = _quotes(quote_bytes, asof, role, zero.day_counter)
        tenor_sets.append(tuple(p.tenor for p in pillars))
        compounding, frequency = _ql_convention(zero)
        calendar = _calendar(zero.tenor_calendar)
        spot_calendar = _calendar(zero.spot_calendar) if zero.spot_calendar else ql.NullCalendar()
        curve_day_counter = _day_counter(role.curve_day_counter)
        result = build_direct_zero_curve(DirectZeroCurveSpec(
            asof, pillars, _day_counter(zero.day_counter), curve_day_counter,
            compounding, frequency, calendar, spot_calendar, zero.spot_lag,
            _business_day(zero.roll_convention), zero.end_of_month, role.extrapolate))
        digest = sha256(repr((role, result.pillar_dates, result.discount_factors,
                              quote_bytes, convention_bytes)).encode()).hexdigest()
        built = BuiltMarket(asof, role.currency, {role.currency: result.curve}, {}, {}, {},
            {f"discount:{role.currency}": {
                "curve_id": f"{role.currency}-{role.name}-{role.convention_id}",
                "recipe": "direct-zero",
                "semantic_role": role.name, "quote_family": role.quote_family,
                "convention_id": role.convention_id,
                "quote_file_sha256": sha256(quote_bytes).hexdigest(),
                "conventions_sha256": sha256(convention_bytes).hexdigest(),
                "role_digest": digest,
            }})
        views[role.name] = build_model_clock_discount_views(
            built, (role.currency,), event_dates)[role.currency]
        digests[role.name] = digest
    if any(tenors != tenor_sets[0] for tenors in tenor_sets[1:]):
        raise UnsupportedInputError("funding roles must declare the same pillar tenors")
    if len(set(views[name].source_identity for name in views)) != len(views):
        raise UnsupportedInputError("funding role sources must have distinct identities")
    return views, digests


__all__ = ["FundingCurveRole", "build_raw_funding_views"]
