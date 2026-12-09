"""Resolve ORE OIS convention terms once for every raw helper adapter."""
from __future__ import annotations

from xml.etree import ElementTree as ET

from ingot.errors import UnsupportedInputError
from ingot.market_types import ResolvedOisConventionSpec


_OIS_FIELDS = {
    "Id", "Index", "SpotLag", "FixedDayCounter", "FixedCalendar", "PaymentLag",
    "EOM", "FixedFrequency", "FixedConvention", "FixedPaymentConvention",
    "Rule", "PaymentCalendar", "RateCutoff",
}


def resolve_ois_convention(root: ET.Element, identifier: str) -> ResolvedOisConventionSpec:
    """Match pinned ORE OisConvention's fields and source defaults.

    Average OIS, dated instruments, observation shifts, and other explicit
    coupon semantics must not silently enter this standard compounded lane.
    """
    matches = [node for node in root.findall("./OIS")
               if (node.findtext("./Id") or "").strip() == identifier]
    if len(matches) != 1:
        raise UnsupportedInputError(
            f"selected OIS convention {identifier!r} is missing or duplicated")
    node = matches[0]
    tags = [item.tag for item in node]
    if len(tags) != len(set(tags)) or set(tags) - _OIS_FIELDS:
        raise UnsupportedInputError(
            f"OIS convention {identifier!r} has duplicate or unsupported fields: {sorted(set(tags)-_OIS_FIELDS)}")

    def value(name, default=None):
        text = (node.findtext(f"./{name}") or "").strip()
        if not text:
            if default is None:
                raise UnsupportedInputError(f"convention {identifier!r} requires explicit {name}")
            return default
        return text

    def nonnegative(name, default=None):
        raw = value(name, default)
        try:
            result = int(raw)
        except ValueError as exc:
            raise UnsupportedInputError(f"invalid OIS {name} in convention {identifier!r}") from exc
        if result < 0:
            raise UnsupportedInputError(f"negative OIS {name} in convention {identifier!r}")
        return result

    eom = value("EOM", "false").casefold()
    if eom not in {"true","yes","1","y","false","no","0","n"}:
        raise UnsupportedInputError(f"invalid OIS EOM in convention {identifier!r}")
    return ResolvedOisConventionSpec(
        identifier=identifier,
        index_name=value("Index"),
        spot_lag=nonnegative("SpotLag"),
        payment_lag=nonnegative("PaymentLag","0"),
        payment_frequency=value("FixedFrequency","Annual"),
        payment_convention=value("FixedPaymentConvention","Following"),
        fixed_convention=value("FixedConvention","Following"),
        fixed_day_counter=value("FixedDayCounter"),
        fixed_calendar=value("FixedCalendar","") or None,
        payment_calendar=value("PaymentCalendar","") or None,
        rule=value("Rule","Backward"),
        end_of_month=eom in {"true","yes","1","y"},
        rate_cutoff=nonnegative("RateCutoff","0"),
    )
