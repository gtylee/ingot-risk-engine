"""Source-configured ORE EUR overnight and Euribor 6M curve bootstrap."""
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

from ingot.errors import UnsupportedInputError
from ingot.errors import MarketSelectionError
from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.market_graph import DependencyEdge, DependencyNode, MarketDependencyGraph
from ingot.market_types import ResolvedMarketRole


@dataclass(frozen=True, slots=True)
class EurCurveSnapshot:
    curve_id: str
    roles: tuple[str, ...]
    day_counter: str
    knots: tuple[tuple[date, float], ...]
    quote_ids: tuple[str, ...]
    residuals: tuple[tuple[str, float], ...]  # Decimal market-rate units.


@dataclass(frozen=True, slots=True)
class EurSwapMarketSources:
    curve_config: Path
    conventions: Path
    market_data: Path
    market_config: Path


@dataclass(frozen=True, slots=True)
class EurSwapCurveClosure:
    asof: date
    discount: EurCurveSnapshot
    euribor_6m: EurCurveSnapshot
    requested_pricing_configuration: str
    selected_pricing_configuration: str
    discounting_configuration: str
    forwarding_configuration: str
    graph_digest: str
    source_hashes: tuple[tuple[str, str], ...]
    skipped_empty_fra_segment: bool


def _qdate(value: date) -> ql.Date:
    return ql.Date(value.day, value.month, value.year)


def _pdate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _read(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError("configured market input must be a regular source file")
    return path.read_bytes()


def _curve(root: ET.Element, curve_id: str, currency: str) -> ET.Element:
    selected = [node for node in root.findall("./YieldCurves/YieldCurve")
                if node.findtext("CurveId") == curve_id]
    if len(selected) != 1:
        raise UnsupportedInputError(f"selected market requires exactly one {curve_id} curve")
    node = selected[0]
    allowed = {"CurveId", "CurveDescription", "Currency", "DiscountCurve", "Segments",
               "InterpolationVariable", "InterpolationMethod", "YieldCurveDayCounter", "Tolerance"}
    tags = [child.tag for child in node]
    if (len(tags) != len(set(tags)) or set(tags) - allowed
            or (node.findtext("Currency") or "").strip().upper() != currency
            or (node.findtext("InterpolationVariable") or "Discount") != "Discount"
            or (node.findtext("InterpolationMethod") or "LogLinear") != "LogLinear"
            or (node.findtext("YieldCurveDayCounter") or "A365") != "A365"
            or (node.findtext("Tolerance") or "0.000000000001") != "0.000000000001"):
        raise UnsupportedInputError(f"unsupported or duplicate selected curve field {curve_id}")
    return node


def _quotes(node: ET.Element, expected_types: tuple[str, ...],
            projection: str | None) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    segments = node.findall("./Segments/Simple")
    if len(segments) != len(expected_types) or len(node.findall("./Segments/*")) != len(segments):
        raise UnsupportedInputError("selected EUR curve has unsupported segment composition")
    result = []
    convention_ids = []
    for segment, kind in zip(segments, expected_types):
        tags = [child.tag for child in segment]
        if (len(tags) != len(set(tags)) or set(tags) -
                {"Type", "Quotes", "Conventions", "ProjectionCurve"}):
            raise UnsupportedInputError("unsupported or duplicate selected curve segment field")
        convention_id = (segment.findtext("Conventions") or "").strip()
        if (not convention_id or segment.findtext("Type") != kind
                or segment.findtext("ProjectionCurve") != projection):
            raise UnsupportedInputError("selected EUR segment convention or projection differs")
        convention_ids.append(convention_id)
        quotes_node = segment.find("Quotes")
        if (quotes_node is None or quotes_node.attrib
                or any(child.tag != "Quote" for child in quotes_node)):
            raise UnsupportedInputError("unsupported selected quote list")
        for quote in segment.findall("./Quotes/Quote"):
            if quote.attrib or not quote.text:
                raise UnsupportedInputError("unsupported selected quote option")
            result.append((kind, quote.text.strip()))
    if len({qid for _, qid in result}) != len(result):
        raise UnsupportedInputError("duplicate selected EUR quote ID")
    return tuple(result), tuple(convention_ids)


def _values(raw: bytes, asof: date, ids: set[str]) -> dict[str, float]:
    result = {}
    for line in raw.decode("utf-8").splitlines():
        fields = line.split()
        if len(fields) != 3 or fields[1] not in ids or fields[0] != asof.strftime("%Y%m%d"):
            continue
        if fields[1] in result:
            raise UnsupportedInputError("duplicate configured EUR quote")
        try:
            value = float(fields[2])
        except ValueError as exc:
            raise UnsupportedInputError("invalid configured EUR market rate") from exc
        if not -1.0 < value < 1.0:
            raise UnsupportedInputError("original EUR market rate is out of decimal units")
        result[fields[1]] = value
    if set(result) != ids:
        raise UnsupportedInputError("configured EUR source quote is missing")
    return result


def _convention(root: ET.Element, tag: str, convention_id: str, expected: dict[str, str]) -> None:
    found = [node for node in root.findall(f"./{tag}") if node.findtext("Id") == convention_id]
    if len(found) != 1 or {child.tag: (child.text or "").strip() for child in found[0]} != expected:
        raise UnsupportedInputError(f"unsupported configured EUR {tag} convention {convention_id}")


def _snapshot(curve_id: str, roles: tuple[str, ...], curve, quotes, helpers, independent) -> EurCurveSnapshot:
    residuals = []
    for (kind, quote_id), helper in zip(quotes, helpers):
        implied = independent(kind, quote_id, helper)
        residuals.append((quote_id, implied))
    return EurCurveSnapshot(curve_id, roles, "A365F",
                            tuple((_pdate(d), float(curve.discount(d))) for d in curve.dates()),
                            tuple(qid for _, qid in quotes), tuple(residuals))


def _build_internal(asof: date, curve_bytes: bytes, convention_bytes: bytes,
                    market_bytes: bytes, mapping_bytes: bytes,
                    role_data: tuple[str, ...], required_indices: tuple[str, ...]
                    ) -> EurSwapCurveClosure:
    config = ET.fromstring(curve_bytes)
    conventions = ET.fromstring(convention_bytes)
    ET.fromstring(mapping_bytes)
    (requested_configuration, selected_configuration, discounting_configuration,
     forwarding_configuration, discount_curve_id, overnight_curve_id,
     euribor_curve_id) = role_data
    discount_node = _curve(config, discount_curve_id, "EUR")
    forward_node = _curve(config, euribor_curve_id, "EUR")
    if (discount_curve_id == euribor_curve_id
            or overnight_curve_id != discount_curve_id
            or (discount_node.findtext("DiscountCurve") or "").strip() != discount_curve_id
            or (forward_node.findtext("DiscountCurve") or "").strip() != discount_curve_id
            or (discount_node.findtext("YieldCurveDayCounter") or "A365") != "A365"
            or (forward_node.findtext("YieldCurveDayCounter") or "A365") != "A365"):
        raise UnsupportedInputError("selected EUR curve roles or dependency differ from the supported recipe")
    dquotes, dconventions = _quotes(discount_node, ("Deposit", "OIS"), None)
    fquotes, fconventions = _quotes(forward_node, ("Deposit", "FRA", "Swap"), euribor_curve_id)
    if (len(dquotes) < 2 or {kind for kind, _ in dquotes} != {"Deposit", "OIS"}
            or not any(kind == "Deposit" for kind, _ in fquotes)
            or not any(kind == "Swap" for kind, _ in fquotes)
            or any(kind == "FRA" for kind, _ in fquotes)):
        raise UnsupportedInputError("selected EUR quote composition is outside the supported deposit/OIS/swap recipe")
    _convention(conventions, "Deposit", dconventions[0],
                {"Id": dconventions[0], "IndexBased": "true", "Index": "EUR-EONIA"})
    _convention(conventions, "OIS", dconventions[1],
                {"Id": dconventions[1], "SpotLag": "2", "Index": "EUR-EONIA",
                 "FixedDayCounter": "A360", "PaymentLag": "1", "EOM": "false",
                 "FixedFrequency": "Annual", "FixedConvention": "Following",
                 "FixedPaymentConvention": "Following", "Rule": "Backward", "RateCutoff": "1"})
    _convention(conventions, "Deposit", fconventions[0],
                {"Id": fconventions[0], "IndexBased": "true", "Index": "EUR-EURIBOR"})
    _convention(conventions, "FRA", fconventions[1],
                {"Id": fconventions[1], "Index": "EUR-EURIBOR-6M"})
    _convention(conventions, "Swap", fconventions[2],
                {"Id": fconventions[2], "FixedCalendar": "TARGET",
                 "FixedFrequency": "Annual", "FixedConvention": "MF",
                 "FixedDayCounter": "30/360", "Index": "EUR-EURIBOR-6M"})
    if not set(required_indices).issubset({"EUR-EONIA", "EUR-EURIBOR-6M"}):
        raise UnsupportedInputError("selected EUR swap index is outside the supported EONIA/Euribor6M roles")
    rates = _values(market_bytes, asof, {qid for _, qid in dquotes + fquotes})
    plan = MarketDependencyGraph((
        DependencyNode(discount_curve_id,
                       f"{selected_configuration}/{discounting_configuration}",
                       "ql-1.44", "ore-eur-overnight-bootstrap-v1",
                       ("discount:EUR", "forward:EUR-EONIA")),
        DependencyNode(euribor_curve_id,
                       f"{selected_configuration}/{forwarding_configuration}",
                       "ql-1.44", "ore-eur-euribor6m-bootstrap-v1",
                       ("forward:EUR-EURIBOR-6M",))),
        (DependencyEdge(discount_curve_id, euribor_curve_id),)).build_plan(asof)
    old = ql.Settings.instance().evaluationDate
    ql.Settings.instance().evaluationDate = _qdate(asof)
    try:
        overnight = ql.Eonia()
        dhelpers = []
        for kind, qid in dquotes:
            if kind == "Deposit":
                if qid != "MM/RATE/EUR/0D/1D":
                    raise UnsupportedInputError("unsupported EUR overnight deposit quote ID")
                helper = ql.DepositRateHelper(rates[qid], ql.Period(1, ql.Days), 0,
                    overnight.fixingCalendar(), overnight.businessDayConvention(),
                    overnight.endOfMonth(), overnight.dayCounter())
            else:
                match = re.fullmatch(r"IR_SWAP/RATE/EUR/2D/1D/(\d+Y(?:\d+M)?|\d+[WM])", qid)
                if match is None:
                    raise UnsupportedInputError("unsupported EUR overnight OIS quote ID")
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
                    raise UnsupportedInputError("unsupported Euribor6M deposit quote ID")
                helper = ql.DepositRateHelper(rates[qid], index)
            else:
                match = re.fullmatch(r"IR_SWAP/RATE/EUR/2D/6M/(\d+)Y", qid)
                if match is None:
                    raise UnsupportedInputError("unsupported Euribor6M swap quote ID")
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
                raise UnsupportedInputError(f"EUR overnight contractual reprice failed for {qid}: {residual}")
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
                raise UnsupportedInputError(f"Euribor6M contractual reprice failed for {qid}: {residual}")
            return residual

        hashes = tuple((name, sha256(raw).hexdigest()) for name, raw in (
            ("curveConfigFile", curve_bytes), ("conventionsFile", convention_bytes),
            ("marketDataFile", market_bytes), ("marketConfigFile", mapping_bytes)))
        return EurSwapCurveClosure(asof,
            _snapshot(discount_curve_id, ("discount:EUR", "forward:EUR-EONIA"), discount,
                      dquotes, dhelpers, independent_d),
            _snapshot(euribor_curve_id, ("forward:EUR-EURIBOR-6M",), projection,
                      fquotes, fhelpers, independent_f),
            requested_configuration, selected_configuration, discounting_configuration,
            forwarding_configuration, plan.digest, hashes, True)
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
           market_bytes: bytes, mapping_bytes: bytes, role_data: tuple[str, ...],
           required_indices: tuple[str, ...]) -> EurSwapCurveClosure:
    command = (sys.executable, "-c", "from ingot.adapters.ore_eur_swap_curves import _worker; _worker()")
    arguments = (asof, curve_bytes, convention_bytes, market_bytes, mapping_bytes,
                 role_data, required_indices)
    child = subprocess.run(command, input=pickle.dumps(arguments), capture_output=True, check=False)
    if child.returncode:
        raise UnsupportedInputError(
            "isolated EUR curve bootstrap failed: " + child.stderr.decode("utf-8", "replace")[-1000:])
    success, value = pickle.loads(child.stdout)
    if not success:
        raise value
    return value


def _curve_id(reference: str, currency: str) -> str:
    parts = reference.split("/")
    if len(parts) != 3 or parts[0] != "Yield" or parts[1].upper() != currency:
        raise UnsupportedInputError("selected market role must reference a direct currency yield curve")
    return parts[2]


def _role_signature(role: ResolvedMarketRole) -> tuple:
    return (role.role, role.requested_configuration, role.selected_configuration,
            tuple((name, mapping.selected_id, tuple(sorted(mapping.values.items())),
                   tuple(sorted(mapping.source_ids.items())))
                  for name, mapping in sorted(role.objects.items())))


def build_eur_swap_curve_closure(
    sources: EurSwapMarketSources, asof: date, pricing_role: ResolvedMarketRole, *,
    required_indices: tuple[str, ...] = ("EUR-EURIBOR-6M",),
) -> EurSwapCurveClosure:
    """Bootstrap the configured EUR overnight discount and Euribor 6M roles.

    The selected configuration and curve identifiers come from the resolved
    ORE ``pricing`` role. The curve recipe remains deliberately limited to the
    validated EUR EONIA OIS / Euribor 6M deposit-and-swap conventions.
    """
    if not isinstance(asof, date):
        raise UnsupportedInputError("EUR market as-of must be a calendar date")
    if not isinstance(pricing_role, ResolvedMarketRole) or pricing_role.role != "pricing":
        raise UnsupportedInputError("a resolved ORE pricing market role is required")
    if (not isinstance(required_indices, tuple) or
            not set(required_indices).issubset({"EUR-EONIA", "EUR-EURIBOR-6M"})):
        raise UnsupportedInputError("requested index roles exceed the supported EUR market")
    raw = tuple(_read(path) for path in (
        Path(sources.curve_config), Path(sources.conventions),
        Path(sources.market_data), Path(sources.market_config)))
    try:
        resolved = resolve_pricing_configuration(Path(sources.market_config),
                                                 pricing_role.requested_configuration)
    except MarketSelectionError as exc:
        raise UnsupportedInputError(f"raw pricing role resolution failed: {exc}") from exc
    if _role_signature(resolved) != _role_signature(pricing_role):
        raise UnsupportedInputError("resolved pricing role does not match its raw market source")
    discounting = resolved.objects["DiscountingCurves"]
    forwarding = resolved.objects["IndexForwardingCurves"]
    discount_reference = discounting.values.get("EUR")
    overnight_reference = forwarding.values.get("EUR-EONIA")
    projection_reference = forwarding.values.get("EUR-EURIBOR-6M")
    if not discount_reference or not overnight_reference or not projection_reference:
        raise UnsupportedInputError("selected pricing configuration lacks required EUR curve roles")
    discount_curve_id = _curve_id(discount_reference, "EUR")
    overnight_curve_id = _curve_id(overnight_reference, "EUR")
    projection_curve_id = _curve_id(projection_reference, "EUR")
    if discount_curve_id != overnight_curve_id or discount_curve_id == projection_curve_id:
        raise UnsupportedInputError("selected EUR discount, EONIA, and Euribor roles differ from supported topology")
    role_data = (
        resolved.requested_configuration, resolved.selected_configuration,
        discounting.selected_id, forwarding.selected_id,
        discount_curve_id, overnight_curve_id, projection_curve_id,
    )
    return _build(asof, *raw, role_data, tuple(sorted(set(required_indices))))


__all__ = ["EurCurveSnapshot", "EurSwapMarketSources", "EurSwapCurveClosure",
           "build_eur_swap_curve_closure"]
