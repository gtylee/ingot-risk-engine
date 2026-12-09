"""Resolve composite Average OIS rate/basis pairs from the selected source."""
from __future__ import annotations

import re
from xml.etree import ElementTree as ET

from ingot.adapters.ore_helper_policy import helper_policy_fields
from ingot.adapters.ore_index_inputs import index_override
from ingot.conventions.indices import resolve_index
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _period
from ingot.market_types import (
    AverageOisCompositeSpec, CurveHelperSegmentSpec, CurveQuoteSpec,
    ResolvedAverageOisConventionSpec,
)


def _text(node, name):
    rows = node.findall(name)
    if len(rows) != 1 or not (rows[0].text or "").strip():
        raise UnsupportedInputError(f"Average OIS source requires one explicit {name}")
    return rows[0].text.strip()


def _convention(root, identifier):
    rows = [node for node in root.findall("./AverageOIS")
            if (node.findtext("Id") or "").strip() == identifier]
    if len(rows) != 1:
        raise UnsupportedInputError(f"selected Average OIS convention {identifier!r} is missing or duplicated")
    node = rows[0]
    required = {"Id","SpotLag","FixedTenor","FixedDayCounter","FixedCalendar",
                "FixedConvention","FixedPaymentConvention","Index","OnTenor","RateCutoff"}
    tags = [child.tag for child in node]
    if not required <= set(tags) or set(tags) - (required | {"FixedFrequency"}) or len(tags) != len(set(tags)):
        raise UnsupportedInputError("Average OIS convention has missing, duplicate or unsupported fields")

    def natural(name):
        raw = _text(node,name)
        if not re.fullmatch(r"\d+",raw):
            raise UnsupportedInputError(f"Average OIS {name} must be a nonnegative integer")
        return int(raw)

    return ResolvedAverageOisConventionSpec(
        identifier, _text(node,"Index"), natural("SpotLag"),
        _text(node,"FixedTenor"), _text(node,"FixedDayCounter"),
        _text(node,"FixedCalendar"), _text(node,"FixedConvention"),
        _text(node,"FixedPaymentConvention"), _text(node,"OnTenor"),
        natural("RateCutoff"), (node.findtext("FixedFrequency") or "Annual").strip(),
    )


def resolve_average_ois_segment(segment: ET.Element, conventions: ET.Element, currency: str):
    """Both source quotes are required; the native report is keyed by spread."""
    if segment.tag != "AverageOIS" or _text(segment,"Type") != "Average OIS":
        raise UnsupportedInputError("Average OIS requires the native composite segment")
    identifier = _text(segment,"Conventions")
    terms = _convention(conventions,identifier)
    try:
        index = resolve_index(terms.index_name)
    except ValueError as exc:
        raise UnsupportedInputError(f"unsupported Average OIS index {terms.index_name!r}") from exc
    if not index.overnight or index.currency != currency:
        raise UnsupportedInputError("Average OIS index differs from selected curve currency")
    if index_override(conventions, index.name) is not None:
        raise UnsupportedInputError("Average OIS selected overnight index override is unsupported")
    composites = []
    quote_specs = []
    quotes = segment.find("Quotes")
    if quotes is None or not len(quotes) or any(node.tag!="CompositeQuote" for node in quotes):
        raise UnsupportedInputError("Average OIS requires explicit rate/spread CompositeQuote pairs")
    for node in quotes:
        if node.attrib or len(node)!=2:
            raise UnsupportedInputError("invalid Average OIS composite quote declaration")
        rate, spread = _text(node,"RateQuote"), _text(node,"SpreadQuote")
        rp, sp = rate.split("/"), spread.split("/")
        if (len(rp)!=6 or rp[:2]!=["IR_SWAP","RATE"] or rp[2]!=currency
                or re.fullmatch(r"\d+D",rp[3]) is None
                or len(sp) not in {6,7} or sp[:2]!=["BASIS_SWAP","BASIS_SPREAD"]
                or sp[4]!=currency):
            raise UnsupportedInputError("Average OIS requires tenor-based swap and basis spread source keys")
        try:
            quote_tenors=tuple(_period(value) for value in (rp[-2],sp[2],sp[3]))
            maturity = _period(rp[-1])
            spread_maturity = _period(sp[-1])
        except (RuntimeError,ValueError) as exc:
            raise UnsupportedInputError("invalid Average OIS source quote tenor") from exc
        if any(tenor.length()<=0 for tenor in quote_tenors):
            raise UnsupportedInputError("Average OIS source index tenors must be positive")
        if maturity.length() <= 0 or spread_maturity != maturity:
            raise UnsupportedInputError("Average OIS rate and spread maturities differ")
        composites.append(AverageOisCompositeSpec(rate,spread,rp[-1]))
        for key in (rate,spread):
            quote_specs.append(CurveQuoteSpec(key,rp[-1],False,"Average OIS",identifier))
    ids = tuple(row.quote_id for row in quote_specs)
    if len(ids)!=len(set(ids)):
        raise UnsupportedInputError("duplicate Average OIS composite source quote")
    # Terminal solver currently supports its native default ordering/maturity
    # policy. Other policies must not silently alter the scalar solve.
    policy = helper_policy_fields(segment)
    if (policy["duplicate_pillar_policy"]!="KeepLast" or policy["priority"]!=0
            or policy["min_distance"]!=1):
        raise UnsupportedInputError("nondefault Average OIS overlap/priority policy is not supported")
    return tuple(quote_specs), CurveHelperSegmentSpec(
        "Average OIS",identifier,ids,segment_tag=segment.tag,
        projection_curve=(segment.findtext("ProjectionCurve") or "").strip() or None,
        average_ois=terms, average_ois_quotes=tuple(composites), **policy,
    )
