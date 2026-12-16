"""Source-backed ordinary index equity tranche with Gaussian bucketing."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_exposure_requirements import ExposurePortfolioRequirements
from ingot.adapters.ore_exposure_selected_market import build_selected_exposure_market
from ingot.adapters.ore_exposure_source import resolve_common_source_files, resolve_currency_configuration_path
from ingot.adapters.ore_fixing_selection import fixing_controls_from_setup, select_fixing_source
from ingot.adapters.ore_market_selection import _configuration, _unique, resolve_market_roles
from ingot.adapters.report_inputs.curvebuilding_credit_common import read_credit_quotes
from ingot.adapters.report_inputs.exposure_ordinary_rows import ExposureOrdinaryRows
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.risk_inputs.ore_credit_risk_source import (
    CreditRiskSource, _bool, _date, _fields, _params, _required, build_source_hazard,
)
from ingot.credit.tranche_bucketing import GaussianTrancheBuckets, expected_equity_tranche_loss
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _calendar
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_npv import OreNpvReportRow


@dataclass(frozen=True, slots=True)
class _Tranche:
    identifier: str
    qualifier: str
    currency: str
    counterparty: str
    netting_set: str
    notional: float
    detach: float
    rate: float
    payer: bool
    settle_accrual: bool
    payment: int
    protection_start: ql.Date
    upfront: ql.Date
    upfront_fee: float
    schedule: ql.Schedule
    constituents: tuple[tuple[str, float], ...]


def _trade(raw, identifier):
    root = ET.fromstring(raw)
    selected = [n for n in root.findall("Trade") if n.get("id") == identifier]
    if root.tag != "Portfolio" or len(selected) != 1 or selected[0].findtext("TradeType") != "SyntheticCDO":
        raise UnsupportedInputError("tranche identity differs from source portfolio")
    node = selected[0]
    _fields(node, {"TradeType", "Envelope", "CdoData"})
    envelope = node.find("Envelope")
    _fields(envelope, {"CounterParty", "NettingSetId", "AdditionalFields"})
    extra = envelope.find("AdditionalFields")
    if extra is not None and (len(extra) or (extra.text or "").strip()):
        raise UnsupportedInputError("tranche envelope overrides are outside scope")
    data = node.find("CdoData")
    _fields(data, {"Qualifier", "SettlesAccrual", "PaysAtDefaultTime", "ProtectionStart", "UpfrontDate",
                   "UpfrontFee", "AttachmentPoint", "DetachmentPoint", "LegData", "BasketData"})
    leg = data.find("LegData")
    _fields(leg, {"LegType", "Payer", "Currency", "Notionals", "DayCounter", "PaymentConvention",
                  "FixedLegData", "ScheduleData"})
    if (_required(leg, "LegType") != "Fixed" or _required(leg, "DayCounter") != "A360"
            or not _bool(_required(data, "PaysAtDefaultTime"))
            or float(_required(data, "AttachmentPoint")) != 0):
        raise UnsupportedInputError("tranche requires zero attachment and a fixed Actual/360 premium paid at default")
    for path, keys in (("Notionals", {"Notional"}), ("FixedLegData", {"Rates"}),
                       ("FixedLegData/Rates", {"Rate"}), ("ScheduleData", {"Rules"})):
        _fields(leg.find(path), keys)
        if any(c.attrib for c in leg.find(path)):
            raise UnsupportedInputError("tranche requires a constant premium schedule")
    rules = leg.find("ScheduleData/Rules")
    _fields(rules, {"StartDate", "EndDate", "Tenor", "Calendar", "Convention", "TermConvention",
                    "Rule", "EndOfMonth", "FirstDate", "LastDate"})
    if (_required(rules, "Rule") != "CDS2015" or any((rules.findtext(k) or "").strip()
            for k in ("FirstDate", "LastDate")) or _bool(rules.findtext("EndOfMonth") or "false")):
        raise UnsupportedInputError("tranche requires regular CDS2015 schedule rules")
    qdate = lambda s: ql.Date.from_date(_date(s))
    schedule = ql.Schedule(qdate(_required(rules, "StartDate")), qdate(_required(rules, "EndDate")),
        ql.Period(_required(rules, "Tenor")), _calendar(_required(rules, "Calendar")),
        _bday(_required(rules, "Convention")), _bday(_required(rules, "TermConvention")),
        ql.DateGeneration.CDS2015, False)
    ccy = _required(leg, "Currency")
    constituents = []
    basket = data.find("BasketData")
    if basket is None or not len(basket):
        raise UnsupportedInputError("tranche requires explicit constituent history")
    for constituent in basket:
        _fields(constituent, {"IssuerId", "Qualifier", "CreditCurveId", "Notional", "Currency"})
        amount = float(_required(constituent, "Notional"))
        if (constituent.tag != "Name" or _required(constituent, "Currency") != ccy
                or not isfinite(amount) or amount <= 0):
            raise UnsupportedInputError("tranche does not yet support defaulted, recovered or cross-currency names")
        constituents.append((_required(constituent, "CreditCurveId"), amount))
    if len({name for name, _ in constituents}) != len(constituents):
        raise UnsupportedInputError("duplicate tranche credit constituents")
    notional, detach, rate, fee = (float(_required(n, k)) for n, k in (
        (leg, "Notionals/Notional"), (data, "DetachmentPoint"),
        (leg, "FixedLegData/Rates/Rate"), (data, "UpfrontFee")))
    if (not all(map(isfinite, (notional, detach, rate, fee))) or not 0 < detach < 1
            or notional <= 0 or rate < 0 or sum(n for _, n in constituents) != notional / detach):
        raise UnsupportedInputError("tranche needs an unamortised basket with consistent positive notionals")
    return _Tranche(identifier, _required(data, "Qualifier"), ccy,
        _required(envelope, "CounterParty"), _required(envelope, "NettingSetId"),
        notional, detach, rate, _bool(_required(leg, "Payer")),
        _bool(_required(data, "SettlesAccrual")), _bday(_required(leg, "PaymentConvention")),
        qdate(_required(data, "ProtectionStart")), qdate(_required(data, "UpfrontDate")), fee,
        schedule, tuple(constituents))


def _engine(raw):
    nodes = ET.fromstring(raw).findall("./Product[@type='SyntheticCDO']")
    if (len(nodes) != 1 or nodes[0].findtext("Model") != "GaussCopula"
            or nodes[0].findtext("Engine") != "Bucketing"):
        raise UnsupportedInputError("tranche requires Gaussian copula bucketing engine")
    _fields(nodes[0], {"Model", "Engine", "ModelParameters", "EngineParameters"})
    model, engine = (_params(nodes[0].find(k)) for k in ("ModelParameters", "EngineParameters"))
    if (set(model) - {"correlation", "min", "max", "steps", "useQuadrature",
                      "useStochasticRecovery", "recoveryRateGrid", "recoveryRateProbabilities"}
            or set(engine) - {"buckets", "SensitivityDecomposition", "useLossDistWhenJustified",
                              "homogeneousPoolWhenJustified", "calibrateConstituentCurves",
                              "calibrationIndexTerms", "SensitivityTemplate"}
            or any(_bool(engine.get(key, "N")) for key in (
                "useLossDistWhenJustified", "homogeneousPoolWhenJustified", "calibrateConstituentCurves"))
            or _bool(model.get("useQuadrature", "N"))
            or not _bool(model.get("useStochasticRecovery", "N"))
            or model.get("recoveryRateGrid") != "Markit2020"):
        raise UnsupportedInputError("tranche requires uncalibrated stochastic Markit2020 bucketing")
    try:
        probs = tuple(float(x) for x in model["recoveryRateProbabilities"].split(","))
        return float(model["min"]), float(model["max"]), int(model["steps"]), int(engine["buckets"]), probs
    except (KeyError, ValueError) as exc:
        raise UnsupportedInputError("tranche integration or recovery controls are missing") from exc


def _correlation(config, todays_market, market_raw, asof, role, terms):
    # Bind exactly one constant maturity column and a quoted detachment. The
    # ordinary engine must not substitute its unused scalar model correlation.
    default = _configuration(todays_market, "default") or {}
    selected = _configuration(todays_market, role.selected_configuration) or {}
    section_default = default.get("BaseCorrelations", "default")
    section_selected = selected.get("BaseCorrelations", section_default)
    reference = None
    for name in dict.fromkeys((section_selected, section_default)):
        section = _unique(todays_market, "BaseCorrelations", name)
        if section is None:
            continue
        rows = [r for r in section if r.get("name") == terms.qualifier]
        if rows:
            if len(rows) != 1 or rows[0].tag != "BaseCorrelation":
                raise UnsupportedInputError("tranche base correlation source is ambiguous")
            reference = (rows[0].text or "").strip()
            break
    if not reference or len(reference.split("/")) != 2 or not reference.startswith("BaseCorrelation/"):
        raise UnsupportedInputError("tranche pricing role has no base-correlation source")
    curve_id = reference.split("/")[-1]
    found = [n for n in config.findall("BaseCorrelations/BaseCorrelation") if n.findtext("CurveId") == curve_id]
    if len(found) != 1:
        raise UnsupportedInputError("tranche base correlation definition is not unique")
    definition = found[0]
    _fields(definition, {"CurveId", "CurveDescription", "Terms", "DetachmentPoints", "SettlementDays",
                        "Calendar", "BusinessDayConvention", "DayCounter", "Extrapolate"})
    tenors = [s.strip() for s in _required(definition, "Terms").split(",")]
    strikes = [s.strip() for s in _required(definition, "DetachmentPoints").split(",")]
    matches = [s for s in strikes if float(s) == terms.detach]
    if (len(tenors) != 1 or len(matches) != 1 or not _bool(_required(definition, "Extrapolate"))
            or int(_required(definition, "SettlementDays")) != 0):
        raise UnsupportedInputError("tranche requires a single extrapolatable correlation tenor and quoted detachment")
    key = f"CDS_INDEX/BASE_CORRELATION/{curve_id}/{tenors[0]}/{matches[0]}"
    return read_credit_quotes(market_raw, {key}, asof)[key]


def _rows(terms, asof, curve, loss):
    currency, notional = terms.currency, terms.notional
    date = ql.Date.from_date(asof)
    if not date < terms.protection_start <= terms.upfront <= terms.schedule.endDate():
        raise UnsupportedInputError("tranche requires future protection and an explicit unsettled upfront")
    discount = curve.discount
    sign = 1. if terms.payer else -1.
    leg = ql.FixedRateLeg(terms.schedule, ql.Actual360(), [notional], [terms.rate], terms.payment)
    premium = protection = previous = 0.
    flows = []
    for i, flow in enumerate(leg):
        coupon = ql.as_coupon(flow)
        if coupon.date() <= date:
            continue
        accrual_start, accrual_end, payment = coupon.accrualStartDate(), coupon.accrualEndDate(), coupon.date()
        start = max(date, accrual_start)
        midpoint = start + (accrual_end - start) // 2
        etl = loss(accrual_end)
        pd, rate = discount(payment), coupon.rate()
        protection += discount(midpoint) * (etl - previous)
        amount = -sign * coupon.amount()
        flows.append(OreCashflowReportRow(terms.identifier, "SyntheticCDO", len(flows)+1, 0,
            payment.to_date(), "Interest", amount, currency, rate, coupon.accrualPeriod(),
            accrual_start.to_date(), accrual_end.to_date(), (-sign*coupon.accruedAmount(date)) or 0.,
            None, None, notional, pd, pd*amount, 1., pd*amount, currency))
        if i == len(leg)-1:
            # Native report uses the contractual fixed leg, while the tranche
            # instrument uses the inclusive last accrual day for pricing.
            coupon = ql.FixedRateCoupon(payment, notional, rate, ql.Actual360(True),
                accrual_start, accrual_end, coupon.referencePeriodStart(), coupon.referencePeriodEnd())
        premium += coupon.amount() / notional * (notional - etl) * pd
        if terms.settle_accrual:
            premium += coupon.accruedAmount(midpoint) / notional * (etl - previous) * pd
        previous = etl

    if not flows:
        raise UnsupportedInputError("expired tranche ordinary rows have not been validated")
    premium_amount = (-sign * terms.upfront_fee * notional) or 0.
    upfront_discount = discount(terms.upfront)
    pv = premium_amount * upfront_discount
    flows.append(OreCashflowReportRow(terms.identifier, "SyntheticCDO", 1, 1,
        terms.upfront.to_date(), "Premium", premium_amount, currency, None, None,
        None, None, None, None, None, None, upfront_discount, pv, 1., pv, currency))
    rebate = ql.CashFlows.accruedAmount(leg, False, terms.protection_start + 1) * upfront_discount
    npv = sign * (protection - premium + rebate) + pv
    maturity = leg[-1].date()
    time = ql.ActualActual(ql.ActualActual.ISDA).yearFraction(date, maturity)
    row = OreNpvReportRow(terms.identifier, "SyntheticCDO", maturity.to_date(), time,
        npv, currency, npv, currency, notional, currency, notional, terms.netting_set, terms.counterparty)
    return ExposureOrdinaryRows((row,), tuple(flows))


def price_ordinary_tranche_partition(source: Path, identifier: str) -> ExposureOrdinaryRows:
    """Price one live, zero-attachment tranche on exact source pricing inputs."""
    source = Path(source).resolve()
    raw = source.read_bytes()
    root = ET.fromstring(raw)
    asof, _, paths = resolve_common_source_files(source, root)
    original = {key: path.read_bytes() for key, path in paths.items()}
    if ("calendarAdjustment" in paths or resolve_currency_configuration_path(source, root) is not None):
        raise UnsupportedInputError("tranche calendar/currency source overrides are outside scope")
    report = read_ore_report_request(root)
    terms = _trade(original["portfolioFile"], identifier)
    if terms.currency != report.base_currency:
        raise UnsupportedInputError("tranche reporting currency must match its premium leg")
    role = resolve_market_roles(root, paths["marketConfigFile"])["pricing"]
    reqs = ExposurePortfolioRequirements(frozenset({terms.currency}), frozenset(),
        frozenset(), frozenset(), frozenset({"SyntheticCDO"}), False)
    today, cutoff = fixing_controls_from_setup(root.find("Setup"))
    fixings = select_fixing_source(paths["fixingDataFile"], asof=asof, imply_today=today, cutoff=cutoff)
    selected = build_selected_exposure_market(
        paths, asof, {"pricing": role}, reqs, (), fixing_selection=fixings)
    discount = role.objects["DiscountingCurves"].values.get(terms.currency)
    if discount not in selected.curves:
        raise UnsupportedInputError("tranche pricing role discount curve could not be built")
    model_min, model_max, steps, buckets, probabilities = _engine(original["pricingEnginesFile"])
    correlation = _correlation(ET.fromstring(original["curveConfigFile"]),
        ET.fromstring(original["marketConfigFile"]), original["marketDataFile"], asof, role, terms)
    credit = CreditRiskSource(asof, terms.currency, paths, role, (), {}, tuple(sorted(
        (key, sha256(value).hexdigest()) for key, value in original.items())))
    curves, losses = [], []
    for name, amount in terms.constituents:
        curve, recovery = build_source_hazard(credit, name)
        if not .1 <= recovery <= .55 or len(probabilities) != 3:
            raise UnsupportedInputError("tranche recovery grid is outside verified Markit2020 scope")
        recoveries = (2 * recovery - .1, recovery, .1)
        if any(not isfinite(p) or p < 0 for p in probabilities) or abs(
                sum(p * r for p, r in zip(probabilities, recoveries, strict=True)) - recovery) > 1e-14:
            raise UnsupportedInputError("expected stochastic recovery differs from configured name recovery")
        curves.append(curve)
        losses.append(tuple(amount * (1-r) for r in recoveries))
    try:
        model = GaussianTrancheBuckets(correlation, model_min, model_max, steps, buckets, terms.notional)
        rows = _rows(terms, asof, selected.curves[discount], lambda day: expected_equity_tranche_loss(
            model, tuple(curve.defaultProbability(day, True) for curve in curves), losses,
            (probabilities,) * len(terms.constituents)))
    except ValueError as exc:
        raise UnsupportedInputError(f"tranche model rejected: {exc}") from exc
    credit.assert_unchanged()
    if source.read_bytes() != raw:
        raise UnsupportedInputError("tranche source entrypoint changed during calculation")
    return rows
