"""Source-selected FRA and averaged overnight marks on calibrated LGM paths."""
from __future__ import annotations

from datetime import date
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.scenario_inputs.exposure_fra_diagnostic import price_original_exposure_fra
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import ExposureLinearCalibratedRun
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.conventions.indices import make_index
from ingot.errors import UnsupportedInputError
from ingot.scenario_pricing.lgm_fra import price_lgm_averaged_coupon, price_lgm_fra
from ingot.scenario_pricing.lgm_rate_fixings import LgmIndexFixings, pydate


def _text(node: ET.Element, name: str) -> str:
    value = node.findtext(name)
    if value is None or not value.strip():
        raise UnsupportedInputError(f"source FRA/averaged overnight missing {name}")
    return value.strip()


def price_exposure_lgm_fra(run: ExposureLinearCalibratedRun):
    """Use validated deterministic source schedule and explicit floating terms.

    The deterministic adapter already rejects altered product terms and
    unsupported legs. Its cashflow dates are reused, not its projected
    floating amounts. Fixings and every future rate are resolved pathwise.
    """
    assembly = run.assembly
    market = run.calibrated_run.pricing_market
    assembly.assert_sources_unchanged()
    if set(assembly.product_types) != {"ForwardRateAgreement", "Swap"}:
        raise UnsupportedInputError("FRA market route requires configured FRA and average OIS")
    source = price_original_exposure_fra(assembly.entrypoint)
    if (source.market.asof != assembly.asof
            or source.market.source_sha256 != assembly.source_sha256):
        raise UnsupportedInputError("validated FRA terms differ from calibrated run source")
    root = ET.fromstring(assembly.source_files["portfolioFile"].read_bytes())
    trades = {node.get("id"): node for node in root.findall("Trade")}
    history = {}
    for line in assembly.source_files["fixingDataFile"].read_text().splitlines():
        row = line.partition("#")[0].split()
        if len(row) != 3:
            continue
        raw_day, name, value = row
        if name not in market.projection_curves:
            continue
        day = date.fromisoformat(raw_day)
        if day <= assembly.asof:
            known = history.setdefault(name, {})
            if day in known and known[day] != float(value):
                raise UnsupportedInputError("conflicting source fixing history")
            known[day] = float(value)
    fixings: dict[str, LgmIndexFixings] = {}

    def fixing_source(name: str) -> LgmIndexFixings:
        if name not in fixings:
            fixings[name] = LgmIndexFixings(market, name, make_index(name), history.get(name, {}))
        return fixings[name]

    dates = market.paths.grid.calendar_dates
    shape = (len(dates), len(market.paths.path_ids))
    result = {trade_id: np.zeros(shape) for trade_id in trades}
    maturities = {trade_id: assembly.asof for trade_id in trades}
    for row in source.cashflows:
        trade = trades[row.trade_id]
        maturities[row.trade_id] = max(maturities[row.trade_id], row.payment_date)
        data = trade.find("./ForwardRateAgreementData")
        if data is not None:
            fixing = fixing_source(_text(data, "Index"))
            maturities[row.trade_id] = date.fromisoformat(_text(data, "EndDate"))
            accrual = fixing.index.dayCounter().yearFraction(
                ql.Date.from_date(row.accrual_start), ql.Date.from_date(row.accrual_end))
            result[row.trade_id] += price_lgm_fra(
                market, fixing, currency=row.currency, fixing_date=row.fixing_date,
                payment_date=row.payment_date, accrual=accrual,
                notional=float(_text(data, "Notional")), strike=float(_text(data, "Strike")),
                position=1 if _text(data, "LongShort") == "Long" else -1,
            )
            continue
        legs = trade.findall("./SwapData/LegData")
        leg = legs[row.leg_number]
        if row.projected_rate is None:
            for i, today in enumerate(dates):
                if today >= row.payment_date:
                    break
                result[row.trade_id][i] += market.cashflow_mark(
                    row.currency, row.amount_local, today, row.payment_date)
            continue
        floating = leg.find("FloatingLegData")
        name = _text(floating, "Index")
        fixing = fixing_source(name)
        index = fixing.index
        start, end = ql.Date.from_date(row.accrual_start), ql.Date.from_date(row.accrual_end)
        calendar = index.fixingCalendar()
        values = tuple(ql.Schedule(start, end, ql.Period(1, ql.Days), calendar,
                                   ql.Following, ql.Following, ql.DateGeneration.Backward, False))
        values = (start, *values[1:-1], end)
        lag = int(_text(floating, "FixingDays"))
        fixing_dates = tuple(pydate(calendar.advance(day, -lag, ql.Days, ql.Preceding))
                             for day in values[:-1])
        result[row.trade_id] += price_lgm_averaged_coupon(
            market, fixing, currency=row.currency,
            value_dates=tuple(pydate(day) for day in values), fixing_dates=fixing_dates,
            accrual=ql.Actual360().yearFraction(start, end),
            signed_notional=(-1 if _text(leg, "Payer").lower()=="true" else 1)
                            *float(_text(leg, "./Notionals/Notional")),
            gearing=1.0, spread=float(_text(floating, "./Spreads/Spread")),
            payment_date=row.payment_date,
        )
    return ExposureLinearPortfolioMarks(
        result, maturities, market.paths.grid.calendar_dates,
        market.paths.identity, market.paths.model_spec_fingerprint)
