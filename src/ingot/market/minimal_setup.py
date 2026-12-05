"""Source-backed EUR curve closure for original ORE MinimalSetup."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import exp, isfinite, log
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.market_graph import DependencyNode, MarketDependencyGraph
from ingot.market_types import BuiltMarket, MarketSnapshot
from ingot.curve_views import ContinuousCurveView, ModelClockCurveView
from ingot.calibration.minimal_setup import (MinimalEurSurfaceBasket,
                                             build_minimal_eur_surface_basket)
from ingot.calibration.lgm.swaption import source_curve_digest


@dataclass(frozen=True, slots=True)
class MinimalSetupEurClosure:
    snapshot: MarketSnapshot
    market: BuiltMarket
    selected_configuration: str
    resolved_configuration: str
    graph_digest: str
    source_hashes: tuple[tuple[str, str], ...]
    quote_residuals: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class MinimalSetupActualCurveBasket:
    """Eleven observed-surface targets bound to the two raw EUR zero curves."""
    closure: MinimalSetupEurClosure
    discount: ModelClockCurveView
    projection: ModelClockCurveView
    basket: MinimalEurSurfaceBasket

    def __post_init__(self):
        discount_digest = source_curve_digest(self.discount)
        projection_digest = source_curve_digest(self.projection)
        if (self.discount.source_identity == self.projection.source_identity
                or self.basket.observation.discount_curve_id != "Yield/EUR/EUR1D"
                or self.basket.observation.projection_curve_id != "Yield/EUR/EUR6M"
                or self.discount.reference_date != self.closure.snapshot.asof
                or self.projection.reference_date != self.closure.snapshot.asof
                or any(dict(self.basket.observation.source_hashes).get(name) != digest
                       for name, digest in self.closure.source_hashes)
                or any(instrument.source_curve_digest != discount_digest
                       or instrument.projection_curve_digest != projection_digest
                       for instrument in self.basket.instruments)):
            raise ValueError("actual MinimalSetup curve target binding is inconsistent")


def _read(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise UnsupportedInputError("MinimalSetup source input must be a regular file")
    return path.read_bytes()


def _unique(node: ET.Element, path: str, description: str) -> ET.Element:
    found = node.findall(path)
    if len(found) != 1:
        raise UnsupportedInputError(f"MinimalSetup needs exactly one {description}")
    return found[0]


def _text(node: ET.Element, path: str, expected: str, description: str) -> None:
    value = (_unique(node, path, description).text or "").strip()
    if value != expected:
        raise UnsupportedInputError(f"MinimalSetup {description} differs from source convention")


def _source_rate(market_bytes: bytes, asof: date, quote_id: str) -> float:
    found = []
    for line in market_bytes.decode("utf-8").splitlines():
        fields = line.partition("#")[0].split()
        if not fields or len(fields) != 3 or fields[1] != quote_id:
            continue
        if fields[0] != asof.strftime("%Y%m%d"):
            raise UnsupportedInputError("selected MinimalSetup quote has a different source asof")
        try:
            rate = float(fields[2])
        except ValueError as exc:
            raise UnsupportedInputError("invalid MinimalSetup quoted rate") from exc
        if not isfinite(rate):
            raise UnsupportedInputError("nonfinite MinimalSetup quoted rate")
        found.append(rate)
    if len(found) != 1:
        raise UnsupportedInputError(f"missing or duplicate MinimalSetup quote {quote_id}")
    return found[0]


def _dated_zero_curve(asof: date, rate: float) -> tuple[ql.YieldTermStructure, date, float]:
    anchor = ql.Date(asof.day, asof.month, asof.year)
    target = ql.TARGET()
    spot = target.advance(anchor, 2, ql.Days, ql.Following)
    maturity = target.advance(spot, ql.Period(1, ql.Years), ql.Following)
    accrual = ql.Actual360().yearFraction(anchor, maturity)
    df = 1.0 / (1.0 + rate * accrual)
    if not isfinite(df) or df <= 0:
        raise UnsupportedInputError("MinimalSetup direct zero implies invalid discount")
    curve = ql.DiscountCurve((anchor, maturity), (1.0, df), ql.Actual360(), target,
                             ql.LogLinear())
    curve.enableExtrapolation()
    implied = (1.0 / curve.discount(maturity) - 1.0) / accrual
    if abs(implied - rate) > 1e-10:
        raise UnsupportedInputError("MinimalSetup source zero instrument fails independent reprice")
    return curve, date(maturity.year(), maturity.month(), maturity.dayOfMonth()), implied - rate


def build_minimal_setup_eur_closure(source_input: Path, *,
                                    required_currencies: tuple[str, ...] = ("EUR",)) -> MinimalSetupEurClosure:
    """Resolve `libor` market roles through ORE's exact `default` fallback.

    The EUR closure is intentionally separate from the GBP, FX and credit
    objects requested elsewhere by the original full analytic configuration.
    """
    if tuple(required_currencies) != ("EUR",):
        raise UnsupportedInputError("MinimalSetup EUR closure cannot omit other required currencies")
    source = Path(source_input)
    files = {name: _read(source / name) for name in (
        "ore.xml", "todaysmarket.xml", "curveconfig.xml", "conventions.xml",
        "market_20160205_flat.txt")}
    setup = ET.fromstring(files["ore.xml"])
    _text(setup, "./Setup/Parameter[@name='asofDate']", "2016-02-05", "asof")
    for role in ("lgmcalibration", "pricing"):
        _text(setup, f"./Markets/Parameter[@name='{role}']", "libor", f"{role} selector")
    market_config = ET.fromstring(files["todaysmarket.xml"])
    if market_config.findall("./Configuration[@id='libor']"):
        raise UnsupportedInputError("MinimalSetup libor selector now has an explicit configuration")
    selected = _unique(market_config, "./Configuration[@id='default']", "default market configuration")
    if (selected.attrib != {"id": "default"}
            or sorted(child.tag for child in selected) !=
            ["DiscountingCurvesId", "YieldCurvesId"]):
        raise UnsupportedInputError("MinimalSetup default configuration has an unsupported market selector")
    _text(selected, "./DiscountingCurvesId", "default", "discount selector")
    _text(selected, "./YieldCurvesId", "default", "yield selector")
    for path, expected in (
        ("./DiscountingCurves[@id='default']/DiscountingCurve[@currency='EUR']", "Yield/EUR/EUR1D"),
        ("./IndexForwardingCurves[@id='default']/Index[@name='EUR-EONIA']", "Yield/EUR/EUR1D"),
        ("./IndexForwardingCurves[@id='default']/Index[@name='EUR-EURIBOR-6M']", "Yield/EUR/EUR6M"),
    ):
        _text(market_config, path, expected, "EUR market role")
    curve_config = ET.fromstring(files["curveconfig.xml"])
    conventions = ET.fromstring(files["conventions.xml"])
    zero_convention = _unique(conventions, "./Zero[Id='EUR-ZERO-CONVENTIONS-TENOR-BASED']",
                              "EUR tenor-based zero convention")
    expected_convention = {"Id": "EUR-ZERO-CONVENTIONS-TENOR-BASED", "TenorBased": "true",
                           "DayCounter": "A360", "Compounding": "Simple",
                           "TenorCalendar": "TARGET", "SpotLag": "2",
                           "SpotCalendar": "TARGET", "EOM": "false"}
    fields = [(child.tag, (child.text or "").strip()) for child in zero_convention]
    if len(fields) != len(expected_convention) or dict(fields) != expected_convention:
        raise UnsupportedInputError("MinimalSetup EUR zero convention has unsupported fields")
    asof = date(2016, 2, 5)
    curves = {}
    quote_values = {}
    residuals = []
    curve_quotes = {}
    for curve_id, quote_id in (
        ("EUR1D", "ZERO/RATE/EUR/EUR1D/A360/1Y"),
        ("EUR6M", "ZERO/RATE/EUR/EUR6M/A360/1Y"),
    ):
        node = _unique(curve_config, f"./YieldCurves/YieldCurve[CurveId='{curve_id}']", curve_id)
        expected_fields = {"CurveId", "CurveDescription", "Currency", "DiscountCurve", "Segments",
                           "InterpolationVariable", "InterpolationMethod", "YieldCurveDayCounter"}
        if curve_id == "EUR1D":
            expected_fields.add("Tolerance")
        tags = [child.tag for child in node]
        if len(tags) != len(set(tags)) or set(tags) != expected_fields:
            raise UnsupportedInputError(f"{curve_id} has unsupported or duplicate curve field")
        for path, expected in (("./Currency", "EUR"), ("./DiscountCurve", ""),
                               ("./InterpolationVariable", "Discount"),
                               ("./InterpolationMethod", "LogLinear"),
                               ("./YieldCurveDayCounter", "A360")):
            _text(node, path, expected, f"{curve_id} curve field")
        if curve_id == "EUR1D":
            _text(node, "./Tolerance", "0.000000000001", "EUR1D tolerance")
        direct = _unique(node, "./Segments/Direct", f"{curve_id} direct segment")
        if (len(node.findall("./Segments/*")) != 1
                or {child.tag for child in direct} != {"Type", "Quotes", "Conventions"}
                or len(direct) != 3):
            raise UnsupportedInputError(f"{curve_id} requires one direct-zero segment")
        _text(direct, "./Type", "Zero", f"{curve_id} segment type")
        _text(direct, "./Conventions", "EUR-ZERO-CONVENTIONS-TENOR-BASED",
              f"{curve_id} convention")
        _text(direct, "./Quotes/Quote", quote_id, f"{curve_id} source quote")
        quotes_node = _unique(direct, "./Quotes", f"{curve_id} quote list")
        if (len(direct.findall("./Quotes/Quote")) != 1 or len(quotes_node) != 1
                or quotes_node.attrib or quotes_node[0].attrib):
            raise UnsupportedInputError(f"{curve_id} requires one quoted pillar")
        rate = _source_rate(files["market_20160205_flat.txt"], asof, quote_id)
        curve, _, residual = _dated_zero_curve(asof, rate)
        curves[curve_id] = curve
        quote_values[quote_id] = rate
        residuals.append((quote_id, residual))
        curve_quotes[curve_id] = ((quote_id, rate),)
    snapshot = MarketSnapshot(asof, "EUR", quote_values, curve_quotes,
                              {"EUR": "EUR1D"},
                              {"EUR-EONIA": "EUR1D", "EUR-EURIBOR-6M": "EUR6M"}, {})
    hashes = tuple((name, sha256(data).hexdigest()) for name, data in files.items())
    provenance = {
        role: {"curve_id": curve_id, "quote_ids": curve_quotes[curve_id][0][:1],
               "source_sha256": dict(hashes), "selector": "libor->default",
               "recipe": "source-direct-zero-simple-a360"}
        for role, curve_id in (("discount:EUR", "EUR1D"),
                               ("forward:EUR-EONIA", "EUR1D"),
                               ("forward:EUR-EURIBOR-6M", "EUR6M"))}
    market = BuiltMarket(asof, "EUR", {"EUR": curves["EUR1D"]},
                         {"EUR-EONIA": curves["EUR1D"], "EUR-EURIBOR-6M": curves["EUR6M"]},
                         {}, {}, provenance)
    graph = MarketDependencyGraph((
        DependencyNode("EUR1D", "MinimalSetup/default", "ql-1.44", "minimal-direct-zero-a360",
                       ("discount:EUR", "forward:EUR-EONIA")),
        DependencyNode("EUR6M", "MinimalSetup/default", "ql-1.44", "minimal-direct-zero-a360",
                       ("forward:EUR-EURIBOR-6M",))), ()).build_plan(asof)
    return MinimalSetupEurClosure(snapshot, market, "libor", "default", graph.digest,
                                  hashes, tuple(residuals))


def minimal_setup_model_views(closure: MinimalSetupEurClosure, *, through_date: date
                              ) -> tuple[ModelClockCurveView, ModelClockCurveView]:
    """Expose source ACT/360 log-linear curves on the common ACT/365F clock.

    `through_date` is an explicit caller-selected extrapolation bound. It is
    never inferred from the observation grid or a swaption target.
    """
    if not isinstance(closure, MinimalSetupEurClosure):
        raise TypeError("actual MinimalSetup EUR closure required")
    asof = closure.snapshot.asof
    if isinstance(through_date, datetime) or not isinstance(through_date, date) or through_date <= asof:
        raise ValueError("explicit future through_date required")
    result = []
    for role, curve in (("EUR1D", closure.market.discount_curves["EUR"]),
                        ("EUR6M", closure.market.forwarding_curves["EUR-EURIBOR-6M"])):
        nodes = tuple((date(day.year(), day.month(), day.dayOfMonth()), float(df))
                      for day, df in curve.nodes())
        if len(nodes) != 2 or nodes[0] != (asof, 1.0) or nodes[-1][0] >= through_date:
            raise ValueError("two-node zero curve and an extrapolation date after the pillar are required")
        maturity_time = (nodes[1][0] - asof).days / 360.0
        slope = log(nodes[1][1]) / maturity_time
        horizon = (through_date - asof).days / 360.0
        digest = sha256(repr((closure.graph_digest, closure.source_hashes, role,
                              nodes, through_date, "ACT/360:LogLinearDiscount")).encode()).hexdigest()
        source = ContinuousCurveView(
            asof, "ACT/360", "LogLinearDiscount:declared-extrapolation", horizon,
            f"minimal-setup:{role}:{digest}",
            lambda day, ref=asof: (day - ref).days / 360.0,
            lambda time, rate=slope: exp(rate * time),
            ((0.0, 1.0), (maturity_time, nodes[1][1])))
        view = ModelClockCurveView(source, nodes)
        for day in (asof, nodes[1][0], through_date):
            qday = ql.Date(day.day, day.month, day.year)
            if abs(view.discount_date(day) - float(curve.discount(qday, True))) > 1e-12:
                raise ValueError("dated model view differs from the source QuantLib zero curve")
        result.append(view)
    return result[0], result[1]


def build_minimal_setup_actual_eur_basket(source_input: Path, *, through_date: date
                                          ) -> MinimalSetupActualCurveBasket:
    """Evaluate all eleven quoted-surface targets on actual raw EUR curves."""
    closure = build_minimal_setup_eur_closure(source_input)
    discount, projection = minimal_setup_model_views(closure, through_date=through_date)
    basket = build_minimal_eur_surface_basket(source_input, discount, projection)
    return MinimalSetupActualCurveBasket(closure, discount, projection, basket)


__all__ = ["MinimalSetupEurClosure", "MinimalSetupActualCurveBasket",
           "build_minimal_setup_eur_closure", "minimal_setup_model_views",
           "build_minimal_setup_actual_eur_basket"]
