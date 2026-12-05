"""Pinned original ORE Example 51 EUR discount and Euribor 6M closure."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import pickle
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.market_graph import DependencyEdge, DependencyNode, MarketDependencyGraph


@dataclass(frozen=True, slots=True)
class EurCurveSnapshot:
    curve_id: str
    roles: tuple[str, ...]
    day_counter: str
    knots: tuple[tuple[date, float], ...]
    quote_ids: tuple[str, ...]
    residuals: tuple[tuple[str, float], ...]  # Decimal market-rate units.


@dataclass(frozen=True, slots=True)
class Example51EurClosure:
    asof: date
    discount: EurCurveSnapshot
    euribor_6m: EurCurveSnapshot
    graph_digest: str
    source_hashes: tuple[tuple[str, str], ...]
    skipped_empty_fra_segment: bool


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _pdate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _read(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError("Example 51 input must be a regular source file")
    return path.read_bytes()


def _curve(root: ET.Element, curve_id: str) -> ET.Element:
    selected = [node for node in root.findall("./YieldCurves/YieldCurve")
                if node.findtext("CurveId") == curve_id]
    if len(selected) != 1:
        raise UnsupportedInputError(f"Example 51 requires exactly one {curve_id} curve")
    node = selected[0]
    allowed = {"CurveId", "CurveDescription", "Currency", "DiscountCurve", "Segments",
               "InterpolationVariable", "InterpolationMethod", "YieldCurveDayCounter", "Tolerance"}
    tags = [child.tag for child in node]
    if (len(tags) != len(set(tags)) or set(tags) - allowed
            or node.findtext("Currency") != "EUR"
            or (node.findtext("InterpolationVariable") or "Discount") != "Discount"
            or (node.findtext("InterpolationMethod") or "LogLinear") != "LogLinear"
            or (node.findtext("YieldCurveDayCounter") or "A365") != "A365"
            or (node.findtext("Tolerance") or "0.000000000001") != "0.000000000001"):
        raise UnsupportedInputError(f"unsupported or duplicate {curve_id} curve field")
    return node


def _quotes(node: ET.Element, expected_types: tuple[str, ...], expected_conventions: tuple[str, ...],
            projection: str | None) -> tuple[tuple[str, str], ...]:
    segments = node.findall("./Segments/Simple")
    if len(segments) != len(expected_types) or len(node.findall("./Segments/*")) != len(segments):
        raise UnsupportedInputError("Example 51 EUR curve has unsupported segment composition")
    result = []
    for segment, kind, convention in zip(segments, expected_types, expected_conventions):
        tags = [child.tag for child in segment]
        if (len(tags) != len(set(tags)) or set(tags) -
                {"Type", "Quotes", "Conventions", "ProjectionCurve"}):
            raise UnsupportedInputError("unsupported or duplicate Example 51 segment field")
        if (segment.findtext("Type") != kind or segment.findtext("Conventions") != convention
                or segment.findtext("ProjectionCurve") != projection):
            raise UnsupportedInputError("Example 51 EUR segment convention or projection differs")
        quotes_node = segment.find("Quotes")
        if (quotes_node is None or quotes_node.attrib
                or any(child.tag != "Quote" for child in quotes_node)):
            raise UnsupportedInputError("unsupported Example 51 quote list")
        for quote in segment.findall("./Quotes/Quote"):
            if quote.attrib or not quote.text:
                raise UnsupportedInputError("unsupported Example 51 quote option")
            result.append((kind, quote.text.strip()))
    if len({qid for _, qid in result}) != len(result):
        raise UnsupportedInputError("duplicate Example 51 EUR quote ID")
    return tuple(result)


def _values(raw: bytes, asof: date, ids: set[str]) -> dict[str, float]:
    result = {}
    for line in raw.decode("utf-8").splitlines():
        fields = line.split()
        if len(fields) != 3 or fields[1] not in ids or fields[0] != asof.strftime("%Y%m%d"):
            continue
        if fields[1] in result:
            raise UnsupportedInputError("duplicate original EUR quote")
        try:
            value = float(fields[2])
        except ValueError as exc:
            raise UnsupportedInputError("invalid original EUR market rate") from exc
        if not -1.0 < value < 1.0:
            raise UnsupportedInputError("original EUR market rate is out of decimal units")
        result[fields[1]] = value
    if set(result) != ids:
        raise UnsupportedInputError("original Example 51 EUR source quote is missing")
    return result


def _convention(root: ET.Element, tag: str, convention_id: str, expected: dict[str, str]) -> None:
    found = [node for node in root.findall(f"./{tag}") if node.findtext("Id") == convention_id]
    if len(found) != 1 or {child.tag: (child.text or "").strip() for child in found[0]} != expected:
        raise UnsupportedInputError(f"unsupported Example 51 {convention_id} convention")


def _snapshot(curve_id: str, roles: tuple[str, ...], curve, quotes, helpers, independent) -> EurCurveSnapshot:
    residuals = []
    for (kind, quote_id), helper in zip(quotes, helpers):
        implied = independent(kind, quote_id, helper)
        residuals.append((quote_id, implied))
    return EurCurveSnapshot(curve_id, roles, "A365F",
                            tuple((_pdate(d), float(curve.discount(d))) for d in curve.dates()),
                            tuple(qid for _, qid in quotes), tuple(residuals))


def _build_internal(asof: date, curve_bytes: bytes, convention_bytes: bytes,
           market_bytes: bytes, mapping_bytes: bytes) -> Example51EurClosure:
    config = ET.fromstring(curve_bytes)
    conventions = ET.fromstring(convention_bytes)
    mappings = ET.fromstring(mapping_bytes)
    selected = mappings.find("./Configuration[@id='default']")
    if (selected is None or selected.findtext("DiscountingCurvesId") != "xois_eur"
            or selected.findtext("IndexForwardingCurvesId") != "default"):
        raise UnsupportedInputError("Example 51 pricing configuration differs")
    discount_role = mappings.find("./DiscountingCurves[@id='xois_eur']/DiscountingCurve[@currency='EUR']")
    eonia_role = mappings.find("./IndexForwardingCurves[@id='default']/Index[@name='EUR-EONIA']")
    euribor_role = mappings.find("./IndexForwardingCurves[@id='default']/Index[@name='EUR-EURIBOR-6M']")
    if tuple((node.text or "").strip() if node is not None else None
             for node in (discount_role, eonia_role, euribor_role)) != (
                 "Yield/EUR/EUR1D", "Yield/EUR/EUR1D", "Yield/EUR/EUR6M"):
        raise UnsupportedInputError("Example 51 selected EUR curve roles differ")
    discount_node, forward_node = _curve(config, "EUR1D"), _curve(config, "EUR6M")
    if (discount_node.findtext("DiscountCurve") != "EUR1D"
            or forward_node.findtext("DiscountCurve") != "EUR1D"
            or discount_node.findtext("YieldCurveDayCounter") != "A365"):
        raise UnsupportedInputError("Example 51 EUR curve dependency or clock differs")
    dquotes = _quotes(discount_node, ("Deposit", "OIS"),
                      ("EUR-EONIA-CONVENTIONS", "EUR-OIS-CONVENTIONS"), None)
    fquotes = _quotes(forward_node, ("Deposit", "FRA", "Swap"),
                      ("EUR-EURIBOR-CONVENTIONS", "EUR-6M-FRA-CONVENTIONS",
                       "EUR-6M-SWAP-CONVENTIONS"), "EUR6M")
    if len(dquotes) != 32 or len(fquotes) != 14 or any(kind == "FRA" for kind, _ in fquotes):
        raise UnsupportedInputError("Example 51 EUR quote composition differs")
    _convention(conventions, "Deposit", "EUR-EONIA-CONVENTIONS",
                {"Id": "EUR-EONIA-CONVENTIONS", "IndexBased": "true", "Index": "EUR-EONIA"})
    _convention(conventions, "OIS", "EUR-OIS-CONVENTIONS",
                {"Id": "EUR-OIS-CONVENTIONS", "SpotLag": "2", "Index": "EUR-EONIA",
                 "FixedDayCounter": "A360", "PaymentLag": "1", "EOM": "false",
                 "FixedFrequency": "Annual", "FixedConvention": "Following",
                 "FixedPaymentConvention": "Following", "Rule": "Backward", "RateCutoff": "1"})
    _convention(conventions, "Deposit", "EUR-EURIBOR-CONVENTIONS",
                {"Id": "EUR-EURIBOR-CONVENTIONS", "IndexBased": "true", "Index": "EUR-EURIBOR"})
    _convention(conventions, "FRA", "EUR-6M-FRA-CONVENTIONS",
                {"Id": "EUR-6M-FRA-CONVENTIONS", "Index": "EUR-EURIBOR-6M"})
    _convention(conventions, "Swap", "EUR-6M-SWAP-CONVENTIONS",
                {"Id": "EUR-6M-SWAP-CONVENTIONS", "FixedCalendar": "TARGET",
                 "FixedFrequency": "Annual", "FixedConvention": "MF",
                 "FixedDayCounter": "30/360", "Index": "EUR-EURIBOR-6M"})
    rates = _values(market_bytes, asof, {qid for _, qid in dquotes + fquotes})
    plan = MarketDependencyGraph((
        DependencyNode("EUR1D", "Example51/default", "ql-1.44", "example51-eur-1d",
                       ("discount:EUR", "forward:EUR-EONIA")),
        DependencyNode("EUR6M", "Example51/default", "ql-1.44", "example51-eur-6m",
                       ("forward:EUR-EURIBOR-6M",))),
        (DependencyEdge("EUR1D", "EUR6M"),)).build_plan(asof)
    old = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = _qdate(asof)
    try:
        overnight = ql.Eonia()
        dhelpers = []
        for kind, qid in dquotes:
            if kind == "Deposit":
                if qid != "MM/RATE/EUR/0D/1D":
                    raise UnsupportedInputError("unsupported EONIA deposit quote ID")
                helper = ql.DepositRateHelper(rates[qid], ql.Period(1, ql.Days), 0,
                    overnight.fixingCalendar(), overnight.businessDayConvention(),
                    overnight.endOfMonth(), overnight.dayCounter())
            else:
                match = re.fullmatch(r"IR_SWAP/RATE/EUR/2D/1D/(\d+Y(?:\d+M)?|\d+[WM])", qid)
                if match is None:
                    raise UnsupportedInputError("unsupported EONIA OIS quote ID")
                helper = ql.OISRateHelper(2, ql.Period(match.group(1)), rates[qid], overnight,
                    paymentLag=1, paymentConvention=ql.Following, paymentFrequency=ql.Annual,
                    paymentCalendar=ql.TARGET(), endOfMonth=False, fixedCalendar=ql.TARGET(),
                    lockoutDays=0, rule=ql.DateGeneration.Backward,
                    convention=ql.Following, fixedDayCount=ql.Actual360())
            dhelpers.append(helper)
        discount = ql.PiecewiseLogLinearDiscount(_qdate(asof), dhelpers, ql.Actual365Fixed(),
                                                 ql.IterativeBootstrap(1e-12))
        discount.discount(discount.maxDate())
        # The configured 50Y projection swaps exceed the 30Y OIS strip.
        # ORE extends the terminal discount segment for their pricing.
        discount.enableExtrapolation()
        discount_handle = ql.YieldTermStructureHandle(discount)
        projection_handle = ql.RelinkableYieldTermStructureHandle()
        index = ql.Euribor6M(projection_handle)
        fhelpers = []
        for kind, qid in fquotes:
            if kind == "Deposit":
                if qid != "MM/RATE/EUR/2D/6M":
                    raise UnsupportedInputError("unsupported Euribor deposit quote ID")
                helper = ql.DepositRateHelper(rates[qid], index)
            else:
                match = re.fullmatch(r"IR_SWAP/RATE/EUR/2D/6M/(\d+)Y", qid)
                if match is None:
                    raise UnsupportedInputError("unsupported Euribor swap quote ID")
                helper = ql.SwapRateHelper(rates[qid], ql.Period(int(match.group(1)), ql.Years),
                    ql.TARGET(), ql.Annual, ql.ModifiedFollowing,
                    ql.Thirty360(ql.Thirty360.USA), index, ql.QuoteHandle(),
                    ql.Period(0, ql.Days), discount_handle)
            fhelpers.append(helper)
        projection = ql.PiecewiseLogLinearDiscount(_qdate(asof), fhelpers, ql.Actual365Fixed())
        projection.discount(projection.maxDate())
        projection_handle.linkTo(projection)

        def independent_d(kind, qid, helper):
            if kind == "Deposit":
                start, end = helper.earliestDate(), helper.maturityDate()
                rate = (discount.discount(start) / discount.discount(end) - 1) / overnight.dayCounter().yearFraction(start, end)
            else:
                tenor = ql.Period(qid.rsplit("/", 1)[-1])
                start = ql.TARGET().advance(_qdate(asof), 2, ql.Days)
                end = start + tenor
                schedule = ql.Schedule(start, end, ql.Period(1, ql.Years), ql.TARGET(),
                                       ql.Following, ql.Following, ql.DateGeneration.Backward, False)
                independent_index = ql.Eonia(discount_handle)
                swap = ql.OvernightIndexedSwap(
                    ql.OvernightIndexedSwap.Payer, 1.0, schedule, rates[qid],
                    ql.Actual360(), independent_index, 0.0, 1, ql.Following,
                    ql.TARGET(), False, ql.RateAveraging.Compound, ql.nullInt(), 0)
                swap.setPricingEngine(ql.DiscountingSwapEngine(discount_handle))
                rate = swap.fairRate()
            residual = rate - rates[qid]
            if abs(residual) > 1e-10:
                raise UnsupportedInputError(f"EONIA contractual reprice failed for {qid}: {residual}")
            return residual

        def independent_f(kind, qid, helper):
            if kind == "Deposit":
                start, end = helper.earliestDate(), helper.maturityDate()
                rate = (projection.discount(start) / projection.discount(end) - 1) / index.dayCounter().yearFraction(start, end)
            else:
                tenor = ql.Period(qid.rsplit("/", 1)[-1])
                start = ql.TARGET().advance(_qdate(asof), 2, ql.Days)
                end = start + tenor
                fixed_schedule = ql.Schedule(start, end, ql.Period(1, ql.Years), ql.TARGET(),
                    ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
                float_schedule = ql.Schedule(start, end, ql.Period(6, ql.Months), ql.TARGET(),
                    ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Backward, False)
                independent_index = ql.Euribor6M(projection_handle)
                swap = ql.VanillaSwap(ql.VanillaSwap.Payer, 1.0, fixed_schedule,
                    rates[qid], ql.Thirty360(ql.Thirty360.USA), float_schedule,
                    independent_index, 0.0, independent_index.dayCounter(),
                    ql.ModifiedFollowing, False)
                swap.setPricingEngine(ql.DiscountingSwapEngine(discount_handle))
                rate = swap.fairRate()
            residual = rate - rates[qid]
            if abs(residual) > 1e-10:
                raise UnsupportedInputError(f"Euribor contractual reprice failed for {qid}: {residual}")
            return residual

        return Example51EurClosure(asof,
            _snapshot("EUR1D", ("discount:EUR", "forward:EUR-EONIA"), discount,
                      dquotes, dhelpers, independent_d),
            _snapshot("EUR6M", ("forward:EUR-EURIBOR-6M",), projection,
                      fquotes, fhelpers, independent_f), plan.digest,
            tuple((name, sha256(raw).hexdigest()) for name, raw in (
                ("curveconfig.xml", curve_bytes), ("conventions.xml", convention_bytes),
                ("market_20160205.txt", market_bytes), ("todaysmarket.xml", mapping_bytes))), True)
    finally:
        ql.Settings.instance().evaluationDate = old


def _worker() -> None:
    """Run the bootstrap in a fresh QuantLib process with no ambient histories."""
    arguments = pickle.load(sys.stdin.buffer)
    try:
        result = (True, _build_internal(*arguments))
    except Exception as exc:
        result = (False, exc)
    pickle.dump(result, sys.stdout.buffer)


@lru_cache(maxsize=8)
def _build(asof: date, curve_bytes: bytes, convention_bytes: bytes,
           market_bytes: bytes, mapping_bytes: bytes) -> Example51EurClosure:
    command = (sys.executable, "-c", "from ingot.market.example51 import _worker; _worker()")
    child = subprocess.run(command, input=pickle.dumps((asof, curve_bytes, convention_bytes,
                           market_bytes, mapping_bytes)), capture_output=True, check=False)
    if child.returncode:
        raise UnsupportedInputError(
            "isolated Example 51 bootstrap failed: " + child.stderr.decode("utf-8", "replace")[-1000:])
    success, value = pickle.loads(child.stdout)
    if not success:
        raise value
    return value


def build_example51_eur_closure(source_input: Path, *,
                                required_currencies: tuple[str, ...] = ("EUR",)) -> Example51EurClosure:
    """Build only the declared EUR role closure from unchanged source bytes."""
    if tuple(required_currencies) != ("EUR",):
        raise UnsupportedInputError("Example 51 EUR closure cannot omit other required currencies")
    source = Path(source_input)
    return _build(date(2016, 2, 5), *(_read(source / name) for name in (
        "curveconfig.xml", "conventions.xml", "market_20160205.txt", "todaysmarket.xml")))


__all__ = ["EurCurveSnapshot", "Example51EurClosure", "build_example51_eur_closure"]
