"""Bounded raw EUR zero-quote curves for OIS and funding roles."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.market_types import BuiltMarket
from .views import build_model_clock_discount_views


def build_raw_funding_views(*, asof: date, quote_file: str | Path,
                            conventions_file: str | Path, dates,
                            roles=("OIS", "BORROW", "LEND")):
    """Build separate ACT/360 source curves from raw simple zero-rate quotes.

    The named ORE zero convention must specify TARGET, 2D spot, A360 and
    simple compounding. No curve or rate is inferred from another role.
    """
    path, convention_path = Path(quote_file), Path(conventions_file)
    if any(p.is_symlink() or not p.is_file() for p in (path, convention_path)):
        raise ValueError("funding quote and convention sources must be regular files")
    source = path.read_bytes()
    convention_bytes = convention_path.read_bytes()
    zero = ET.fromstring(convention_bytes).find("./Zero[Id='EUR-ZERO-CONVENTIONS-TENOR-BASED']")
    if zero is None or any((zero.findtext(tag) or "").strip() != expected
                            for tag, expected in (("DayCounter", "A360"), ("Compounding", "Simple"),
                                                  ("TenorCalendar", "TARGET"), ("SpotLag", "2"),
                                                  ("SpotCalendar", "TARGET"))):
        raise ValueError("unsupported raw EUR funding zero convention")
    wanted = tuple(roles)
    if wanted != ("OIS", "BORROW", "LEND"):
        raise ValueError("funding requires explicit OIS, BORROW and LEND roles")
    quotes: dict[str, dict[int, float]] = {role: {} for role in wanted}
    for line in source.decode("utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        if len(parts) != 3 or parts[0] != asof.strftime("%Y%m%d"):
            raise ValueError("funding quote must have exact as-of, ID and decimal zero rate")
        match = re.fullmatch(r"ZERO/RATE/EUR/(OIS|BORROW|LEND)/A360/([1-9][0-9]*)Y", parts[1])
        if match is None:
            raise ValueError("unsupported raw funding zero quote ID")
        role, tenor = match[1], int(match[2])
        rate = float(parts[2])
        if not isfinite(rate) or rate <= -1:
            raise ValueError("raw funding zero rate must be finite and greater than -1")
        if tenor in quotes[role]:
            raise ValueError("duplicate funding curve tenor")
        quotes[role][tenor] = rate
    if any(len(values) < 2 or set(values) != set(quotes["OIS"]) for values in quotes.values()):
        raise ValueError("each funding role needs the same two or more declared tenors")
    anchor = ql.Date(asof.day, asof.month, asof.year)
    calendar = ql.TARGET()
    spot = calendar.advance(anchor, 2, ql.Days, ql.Following)
    views = {}
    digests = {}
    for role, values in quotes.items():
        dates_q = [anchor]
        factors = [1.0]
        for tenor, rate in sorted(values.items()):
            maturity = calendar.advance(spot, ql.Period(tenor, ql.Years), ql.Following)
            fraction = ql.Actual360().yearFraction(anchor, maturity)
            df = 1.0 / (1.0 + rate * fraction)
            if df <= 0:
                raise ValueError("funding zero quote yields nonpositive discount")
            dates_q.append(maturity)
            factors.append(df)
        curve = ql.DiscountCurve(dates_q, factors, ql.Actual360(), calendar)
        role_digest = sha256(repr((role, tuple(sorted(values.items())), source,
                                  convention_bytes)).encode()).hexdigest()
        built = BuiltMarket(asof, "EUR", {"EUR": curve}, {}, {}, {},
                            {"discount:EUR": {"curve_id": f"EUR-{role}",
                                              "recipe": "direct-zero",
                                              "quote_file_sha256": sha256(source).hexdigest(),
                                              "conventions_sha256": sha256(convention_bytes).hexdigest(),
                                              "role_digest": role_digest}})
        views[role] = build_model_clock_discount_views(built, ("EUR",), tuple(dates))["EUR"]
        digests[role] = role_digest
    if len({views[role].source_identity for role in wanted}) != 3:
        raise ValueError("funding role source identities must be distinct")
    return views, digests
