"""Strict raw ORE SpreadCDS input selection without market fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from xml.etree import ElementTree as ET


@dataclass(frozen=True)
class RawCreditInputs:
    asof: date
    curve_id: str
    obligor: str
    currency: str
    discount_curve_id: str
    convention_id: str
    curve_day_count: str
    extrapolation: bool
    recovery: float
    quotes: tuple[tuple[str, float], ...]
    convention: tuple[tuple[str, str], ...]
    source_digests: tuple[tuple[str, str], ...]


def parse_spread_cds_inputs(*, asof: date, curve_id: str, curveconfig_xml: str,
                            conventions_xml: str, market_text: str,
                            obligor: str) -> RawCreditInputs:
    """Select one named curve from unchanged XML and date-prefixed market rows."""
    if not isinstance(asof, date) or not curve_id or not obligor:
        raise ValueError("asof, curve_id, and obligor are required")
    roots = (ET.fromstring(curveconfig_xml), ET.fromstring(conventions_xml))
    curves = [node for node in roots[0].iter("DefaultCurve")
              if node.findtext("CurveId") == curve_id]
    if len(curves) != 1:
        raise ValueError("exactly one named DefaultCurve is required")
    curve = curves[0]
    allowed_curve = {"CurveId", "CurveDescription", "Currency", "Type", "DiscountCurve",
                     "DayCounter", "RecoveryRate", "Quotes", "Conventions", "Extrapolation"}
    if any(child.tag not in allowed_curve for child in curve):
        raise ValueError("unsupported material DefaultCurve field")
    tags = [child.tag for child in curve]
    if len(tags) != len(set(tags)):
        raise ValueError("duplicate DefaultCurve declaration")
    def required(node, tag):
        value = node.findtext(tag)
        if value is None or not value.strip():
            raise ValueError(f"missing {tag}")
        return value.strip()
    if required(curve, "Type") != "SpreadCDS":
        raise ValueError("only SpreadCDS is supported")
    if any(curve.find(tag) is not None for tag in
           ("StartDate", "RunningSpread", "IndexTerm", "ImplyDefaultFromMarket",
            "AllowNegativeRates", "BootstrapConfig")):
        raise ValueError("custom SpreadCDS configuration is unsupported")
    currency = required(curve, "Currency")
    convention_id = required(curve, "Conventions")
    discount_id = required(curve, "DiscountCurve")
    recovery_key = required(curve, "RecoveryRate")
    recovery_parts = recovery_key.split("/")
    if len(recovery_parts) != 5 or recovery_parts[:3] != ["RECOVERY_RATE", "RATE", obligor] or \
       recovery_parts[-1] != currency:
        raise ValueError("recovery quote does not match obligor")
    quote_nodes = curve.findall("./Quotes/Quote")
    if any(q.attrib or not q.text or not q.text.strip() for q in quote_nodes):
        raise ValueError("optional or empty CDS quotes are unsupported")
    quote_keys = [q.text.strip() for q in quote_nodes]
    if not quote_keys or len(set(quote_keys)) != len(quote_keys):
        raise ValueError("unique explicit CDS quotes are required")
    if any(key.split("/")[:5] != ["CDS", "CREDIT_SPREAD", obligor,
                                      recovery_parts[-2], currency] or
           len(key.split("/")) != 6 for key in quote_keys):
        raise ValueError("CDS quote obligor or currency mismatch")
    conventions = [node for node in roots[1].iter("CDS")
                   if node.findtext("Id") == convention_id]
    if len(conventions) != 1:
        raise ValueError("exactly one named CDS convention is required")
    allowed_convention = {"Id", "SettlementDays", "Calendar", "Frequency",
                          "PaymentConvention", "Rule", "DayCounter", "SettlesAccrual",
                          "PaysAtDefaultTime"}
    if any(child.tag not in allowed_convention for child in conventions[0]):
        raise ValueError("unsupported material CDS convention field")
    convention_tags = [child.tag for child in conventions[0]]
    if len(convention_tags) != len(set(convention_tags)):
        raise ValueError("duplicate CDS convention declaration")
    fields = ("SettlementDays", "Calendar", "Frequency", "PaymentConvention",
              "Rule", "DayCounter", "SettlesAccrual", "PaysAtDefaultTime")
    convention = tuple((name, required(conventions[0], name)) for name in fields)
    rows = {}
    for line in market_text.splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if len(parts) != 3:
            raise ValueError("market row must be date key value")
        raw_date, key, raw_value = parts
        if raw_date != asof.strftime("%Y%m%d") or key not in set(quote_keys + [recovery_key]):
            continue
        if key in rows:
            raise ValueError(f"duplicate market quote {key}")
        value = float(raw_value)
        if not isfinite(value):
            raise ValueError("market quotes must be finite")
        rows[key] = value
    for key in (*quote_keys, recovery_key):
        if key not in rows:
            raise ValueError(f"missing market quote {key}")
    recovery = rows[recovery_key]
    if not 0 <= recovery < 1:
        raise ValueError("recovery must be in [0, 1)")
    quotes = tuple((key, rows[key]) for key in quote_keys)
    if any(value <= 0 for _, value in quotes):
        raise ValueError("CDS spreads must be positive decimal rates")
    sources = (("curveconfig", curveconfig_xml), ("conventions", conventions_xml),
               ("market", market_text))
    extrapolation_text = (curve.findtext("Extrapolation") or "false").lower()
    if extrapolation_text not in ("true", "false"):
        raise ValueError("invalid extrapolation flag")
    return RawCreditInputs(asof, curve_id, obligor, currency, discount_id,
                           convention_id, required(curve, "DayCounter"),
                           extrapolation_text == "true",
                           recovery, quotes, convention,
                           tuple((name, sha256(raw.encode()).hexdigest()) for name, raw in sources))
