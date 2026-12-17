"""Bounded ordinary reports for one source-selected European EUR swaption.

This route is intentionally separate from scenario valuation and only admits
the public short, physically settled EUR payer/receiver shape that has been
compared with pinned ORE.  It writes deterministic ordinary NPV and projected
underlying cashflow reports; it does not run exposure or XVA analytics.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path

import QuantLib as ql

from ingot.adapters.ore_exposure_errors import ExposureMarketAssemblyError
from ingot.adapters.ore_exposure_requirements import portfolio_market_requirements
from ingot.adapters.ore_exposure_selected_market import build_selected_exposure_market
from ingot.adapters.ore_exposure_source import resolve_common_source_files
from ingot.adapters.ore_fixing_selection import fixing_controls_from_setup, select_fixing_source
from ingot.adapters.ore_market_selection import resolve_market_roles
from ingot.adapters.ore_trade_input import _use_at_par_coupons_curves
from ingot.adapters.report_inputs.exposure_european_swaption_schedule import _ql_date
from ingot.adapters.report_inputs.exposure_european_swaption_source import _parse_trade, _surface
from ingot.adapters.report_inputs.exposure_european_swaption_types import (
    ExposureEuropeanSwaptionError,
)
from ingot.adapters.report_inputs.exposure_european_swaption_valuation import _price_contract
from ingot.errors import UnsupportedInputError
from ingot.reports.ore_cashflow import OreCashflowReportRow
from ingot.reports.ore_npv import OreNpvReportRow
from ingot.reports.ore_csv_schema import _maturity_time
from ingot.adapters.report_inputs.ore_request import read_ore_report_request


@dataclass(frozen=True, slots=True)
class OrdinarySwaptionReports:
    trade_ids: tuple[str, ...]
    npv_rows: tuple[OreNpvReportRow, ...]
    cashflow_rows: tuple[OreCashflowReportRow, ...]
    source_sha256: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if (len(self.trade_ids) != 1
                or tuple(row.trade_id for row in self.npv_rows) != self.trade_ids
                or not self.cashflow_rows
                or {row.trade_id for row in self.cashflow_rows} != set(self.trade_ids)
                or not self.source_sha256
                or any(len(digest) != 64 for _, digest in self.source_sha256)):
            raise ValueError("ordinary swaption report rows are incomplete or unbound")


def _validate_unextended_terms(trade):
    """Reject schedule and coupon extensions the selected pricer does not interpret."""
    def admitted(node, allowed, repeated=()):
        tags = [child.tag for child in node]
        if set(tags) - set(allowed.split()) or any(tags.count(t) > 1 and t not in repeated for t in set(tags)):
            raise UnsupportedInputError(f"unsupported ordinary swaption fields in {node.tag}")

    data = trade.find("./SwaptionData")
    if data is None or data.find("OptionData") is None:
        raise UnsupportedInputError("ordinary swaption option data is missing")
    admitted(data, "OptionData LegData", ("LegData",))
    admitted(data.find("OptionData"),
             "LongShort OptionType Style Settlement SettlementMethod PayOffAtExpiry "
             "PremiumAmount PremiumCurrency PremiumPayDate ExerciseDates")
    for leg in data.findall("LegData"):
        admitted(leg, "LegType Payer Currency Notionals DayCounter PaymentConvention "
                      "FloatingLegData FixedLegData ScheduleData")
        for path, tags in (
                ("Notionals", "Notional"), ("FloatingLegData", "Index Spreads"),
                ("FloatingLegData/Spreads", "Spread"), ("FixedLegData", "Rates"),
                ("FixedLegData/Rates", "Rate"), ("ScheduleData", "Rules"),
                ("ScheduleData/Rules", "StartDate EndDate Tenor Calendar Convention TermConvention "
                                       "Rule EndOfMonth FirstDate LastDate")):
            element = leg.find(path)
            if element is not None:
                admitted(element, tags)
        if any(node.attrib for node in leg.iter()):
            raise UnsupportedInputError("ordinary swaption dated or attributed coupon terms unsupported")


def _price_market_risk_ordinary_swaption(ore_xml: str | Path, *,
                                         trade_id: str | None = None) -> OrdinarySwaptionReports:
    """Price one source-selected European swaption from its original portfolio."""
    entrypoint = Path(ore_xml).resolve()
    try:
        source_xml = entrypoint.read_bytes()
        root = ET.fromstring(source_xml)
        setup = root.find("./Setup")
        if root.tag != "ORE" or setup is None:
            raise UnsupportedInputError("ordinary swaption requires an ORE entrypoint")
        report_request = read_ore_report_request(root)
        if "npv" not in report_request.active_by_name or report_request.base_currency != "EUR":
            raise UnsupportedInputError("ordinary swaption reports require the verified EUR base currency")
        asof, input_dir, source_files = resolve_common_source_files(entrypoint, root)
        all_sources = {"oreXml": entrypoint, **source_files}
        before = tuple(sorted((label, sha256(path.read_bytes()).hexdigest())
                              for label, path in all_sources.items()))
        if dict(before)["oreXml"] != sha256(source_xml).hexdigest():
            raise UnsupportedInputError("ordinary swaption ORE request changed during resolution")
        portfolio_path = source_files["portfolioFile"]
        if not portfolio_path.is_relative_to(input_dir):
            raise UnsupportedInputError("ordinary swaption portfolio lies outside configured input directory")
        engine = ET.parse(source_files["pricingEnginesFile"]).getroot()
        entries = engine.findall("./Product[@type='EuropeanSwaption']")
        if (len(entries) != 1 or entries[0].findtext("Model") != "BlackBachelier"
                or entries[0].findtext("Engine") != "BlackBachelierSwaptionEngine"
                or entries[0].findall("./ModelParameters/*")
                or any(p.tag != "Parameter" or p.attrib != {"name": "SensitivityTemplate"}
                       or len(p) for p in entries[0].findall("./EngineParameters/*"))
                or not _use_at_par_coupons_curves(setup)):
            raise UnsupportedInputError("selected European swaption engine or coupon convention unsupported")
        portfolio = ET.parse(portfolio_path).getroot()
        all_nodes = portfolio.findall("./Trade") if portfolio.tag == "Portfolio" else []
        all_ids = tuple((node.get("id") or "").strip() for node in all_nodes)
        if (not all_ids or any(not value for value in all_ids)
                or len(set(all_ids)) != len(all_ids)):
            raise UnsupportedInputError("ordinary swaption source portfolio IDs are empty or ambiguous")
        selected_nodes = tuple(node for node in all_nodes
                               if trade_id is None or (node.get("id") or "").strip() == trade_id)
        if (len(selected_nodes) != 1
                or (selected_nodes[0].findtext("./TradeType") or "").strip() != "Swaption"):
            raise UnsupportedInputError("ordinary swaption route requires one exact source Swaption trade ID")
        nodes = selected_nodes
        _validate_unextended_terms(nodes[0])

        roles = resolve_market_roles(root, source_files["marketConfigFile"])
        role = roles["pricing"]
        requirements = portfolio_market_requirements(
            portfolio_path, "EUR", trade_ids=tuple(node.get("id") for node in nodes))
        if (requirements.currencies != {"EUR"} or requirements.indexes != {"EUR-EURIBOR-3M"}
                or asof >= date.fromisoformat(
                    nodes[0].findtext("./SwaptionData/OptionData/ExerciseDates/ExerciseDate", ""))):
            raise UnsupportedInputError("ordinary swaption requires EUR 3M and a future exercise")
        selected = role.objects
        discount_ref = selected["DiscountingCurves"].values.get("EUR")
        projection_ref = selected["IndexForwardingCurves"].values.get("EUR-EURIBOR-3M")
        vol_ref = selected["SwaptionVolatilities"].values.get("EUR")
        if (discount_ref != "Yield/EUR/EUR1D"
                or projection_ref != "Yield/EUR/EUR3M"
                or vol_ref != "SwaptionVolatility/EUR/EUR_SW_N"):
            raise UnsupportedInputError("ordinary swaption pricing roles differ from the verified EUR market")
        imply_today, cutoff = fixing_controls_from_setup(setup)
        fixing_selection = select_fixing_source(source_files["fixingDataFile"], asof=asof,
                                                imply_today=imply_today, cutoff=cutoff)
        market = build_selected_exposure_market(source_files, asof, {"pricing": role},
                                                requirements, (), fixing_selection=fixing_selection)
        discount = ql.YieldTermStructureHandle(market.curves[discount_ref])
        projection = ql.YieldTermStructureHandle(market.curves[projection_ref])
        q_asof = _ql_date(asof)
        if discount.referenceDate() != q_asof or projection.referenceDate() != q_asof:
            raise UnsupportedInputError("ordinary swaption selected curves must share the ORE as-of date")
        contract = _parse_trade(nodes[0], asof)
        ql.Settings.instance().evaluationDate = q_asof
        # Independently bind option direction and underlying payer directions.
        # This route supports the native short Call on a receive-fixed/pay-float
        # EUR swap only; other orientations need their own native control.
        if (contract.position_sign != -1.0 or contract.settlement != "Physical"
                or contract.settlement_method != "PhysicalOTC"
                or contract.currency != "EUR"
                or contract.exercise_date != contract.fixed_start
                or contract.fixed_payer is not False
                or contract.floating_payer is not True
                or contract.fixed_payer == contract.floating_payer):
            raise UnsupportedInputError("ordinary swaption supports only the verified short physical EUR payer/receiver shape")
        if (contract.premium_amount <= 0.0 or contract.premium_currency != "EUR"
                or contract.premium_pay_date != contract.exercise_date):
            raise UnsupportedInputError(
                "ordinary swaption requires a positive EUR premium payable on the exercise date")
        surface, _, quote_count = _surface(
            source_files["curveConfigFile"], source_files["marketDataFile"], asof, "EUR_SW_N")
        if not quote_count or surface.volatilityType() != ql.Normal:
            raise UnsupportedInputError("ordinary swaption requires the complete selected EUR normal surface")
        # ORE uses its legacy at-par Ibor coupon convention for this source
        # route. Keep process-global QuantLib state scoped and restored.
        priced = _price_contract(
            contract, asof=asof, discount=discount, projection=projection,
            volatility=surface,
        )
        if priced.currency != "EUR" or not priced.cashflow_rows:
            raise UnsupportedInputError("ordinary swaption result does not match the verified EUR report shape")
        npv = OreNpvReportRow(
            trade_id=contract.trade_id, trade_type="Swaption", maturity=priced.maturity,
            maturity_time=_maturity_time(asof, priced.maturity), npv_local=priced.npv,
            npv_currency="EUR", npv_base=priced.npv, base_currency="EUR",
            notional=contract.notional, notional_currency="EUR", notional_base=contract.notional,
            netting_set=contract.netting_set, counterparty=contract.counterparty,
        )
        hashes = tuple(sorted((label, sha256(path.read_bytes()).hexdigest())
                              for label, path in all_sources.items()))
        if before != hashes:
            raise UnsupportedInputError("ordinary swaption source changed during pricing")
        return OrdinarySwaptionReports((contract.trade_id,), (npv,), priced.cashflow_rows, hashes)
    except (ExposureMarketAssemblyError, ExposureEuropeanSwaptionError, KeyError, ValueError,
            OSError, ET.ParseError, RuntimeError) as exc:
        raise UnsupportedInputError(f"ordinary selected-market swaption pricing is unsupported: {exc}") from exc


def price_market_risk_ordinary_swaption(ore_xml: str | Path, *,
                                        trade_id: str | None = None) -> OrdinarySwaptionReports:
    """Apply ORE's process-global coupon convention within a restored scope."""
    settings = ql.Settings.instance()
    old_date = settings.evaluationDate
    old_at_par = bool(ql.IborCoupon.usingAtParCoupons())
    try:
        ql.IborCoupon.createAtParCoupons()
        return _price_market_risk_ordinary_swaption(ore_xml, trade_id=trade_id)
    finally:
        settings.evaluationDate = old_date
        if old_at_par:
            ql.IborCoupon.createAtParCoupons()
        else:
            ql.IborCoupon.createIndexedCoupons()
