"""Strict raw ORE SpreadCDS input selection without market fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.conventions.daycounts import day_counter
from ingot.credit.bootstrap import (CdsScheduleConvention, CreditSpreadQuote,
                                    SpreadCdsBootstrapSpec)


@dataclass(frozen=True, slots=True)
class RawCreditInputs(SpreadCdsBootstrapSpec):
    """Parsed ORE credit source with the resolved core bootstrap contract."""

    convention_id: str
    source_quote_keys: tuple[str, ...]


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
    currency = required(curve, "Currency").upper()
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
    raw_convention = {name: required(conventions[0], name) for name in fields}
    try:
        settlement_days = int(raw_convention["SettlementDays"])
    except ValueError as exc:
        raise ValueError("invalid CDS settlement days") from exc
    if raw_convention["Calendar"] != "WeekendsOnly":
        raise ValueError("unsupported CDS schedule convention")
    frequency_values = {"Quarterly": ql.Quarterly}
    payment_values = {"Following": ql.Following,
                      "ModifiedFollowing": ql.ModifiedFollowing}
    rule_values = {"CDS2015": ql.DateGeneration.CDS2015,
                   "TwentiethIMM": ql.DateGeneration.TwentiethIMM}
    try:
        frequency = frequency_values[raw_convention["Frequency"]]
        payment_convention = payment_values[raw_convention["PaymentConvention"]]
        date_generation_rule = rule_values[raw_convention["Rule"]]
    except KeyError as exc:
        raise ValueError("unsupported CDS schedule convention") from exc
    bool_fields = (raw_convention["SettlesAccrual"].lower(),
                   raw_convention["PaysAtDefaultTime"].lower())
    if any(value not in ("true", "false") for value in bool_fields):
        raise ValueError("invalid CDS settlement flags")
    convention = CdsScheduleConvention(
        settlement_days=settlement_days, calendar=ql.WeekendsOnly(),
        frequency=frequency, payment_convention=payment_convention,
        date_generation_rule=date_generation_rule,
        coupon_day_counter=day_counter(raw_convention["DayCounter"]),
        settles_accrual=bool_fields[0] == "true",
        pays_at_default_time=bool_fields[1] == "true")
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
        value = float(raw_value)
        if not isfinite(value):
            raise ValueError("market quotes must be finite")
        if key in rows and rows[key] != value:
            raise ValueError(f"conflicting duplicate market quote {key}")
        rows[key] = value
    for key in (*quote_keys, recovery_key):
        if key not in rows:
            raise ValueError(f"missing market quote {key}")
    recovery = rows[recovery_key]
    if not 0 <= recovery < 1:
        raise ValueError("recovery must be in [0, 1)")
    quotes = []
    for key in quote_keys:
        tenor = key.rsplit("/", 1)[-1]
        if not tenor.endswith("Y") or not tenor[:-1].isdigit() or int(tenor[:-1]) <= 0:
            raise ValueError("only positive year CDS tenors are supported")
        quotes.append(CreditSpreadQuote(int(tenor[:-1]), rows[key]))
    sources = (("curveconfig", curveconfig_xml), ("conventions", conventions_xml),
               ("market", market_text))
    # DefaultCurveConfig::Config defaults extrapolation to true in pinned ORE.
    extrapolation_text = (curve.findtext("Extrapolation") or "true").lower()
    if extrapolation_text not in ("true", "false"):
        raise ValueError("invalid extrapolation flag")
    return RawCreditInputs(
        asof=asof, curve_id=curve_id, obligor=obligor, currency=currency,
        discount_curve_id=discount_id,
        curve_day_count=day_counter(required(curve, "DayCounter")).name(),
        extrapolation=extrapolation_text == "true", recovery=recovery,
        quotes=tuple(quotes), convention=convention,
        source_digests=tuple((name, sha256(raw.encode()).hexdigest())
                             for name, raw in sources),
        convention_id=convention_id, source_quote_keys=tuple(quote_keys))
