"""Bounded raw named-index EUR swap, SpreadCDS and funding orchestration."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Sequence

import QuantLib as ql

from ingot.adapters.ore_input import read_request
from ingot.errors import UnsupportedInputError
from ingot.adapters.ore_market_build import build_source_bound_market
from ingot.adapters.ore_market_snapshot import load_market_snapshot
from ingot.adapters.ore_credit_input import parse_spread_cds_inputs
from ingot.adapters.lgm_calibration_input import to_lgm_params
from ingot.calibration import (LGMCalibrationSpec, SwaptionConvention, calibrate_lgm,
                               compile_lgm_basket, parse_ore_swaption_quotes, source_curve_digest)
from ingot.credit.bootstrap import (BootstrappedCreditCurve, bootstrap_spread_cds,
                                    credit_inputs_on_dates)
from ingot.domain import Swap
from ingot.funding.kernel import FundingResult, calculate_funding
from ingot.market import (build_model_clock_discount_views,
                          build_model_clock_projection_view, build_raw_named_index_market,
                          compile_cashflow_specs)
from ingot.adapters.market_inputs.raw_funding import FundingCurveRole, build_raw_funding_views
from ingot.scenario_pricing import price_named_index_swap_paths
from ingot.simulation import MultiCcyLgmParams, SimulationConfig, SimulationGrid, simulate

from .orchestration import (CalibratedRawXvaRun, RawScenarioSwapRun,
                            _assemble_uncollateralized_xva)


@dataclass(frozen=True, slots=True)
class RawNamedIndexXvaRun:
    """Raw swap XVA with dual-curve deterministic-basis LGM calibration."""
    xva: CalibratedRawXvaRun
    counterparty_credit: BootstrappedCreditCurve
    own_credit: BootstrappedCreditCurve
    funding: FundingResult
    projection_diagnostics: dict
    funding_source_digests: dict[str, str]
    calibration_scope: str = "DUAL-CURVE DETERMINISTIC BASIS"

    @property
    def computed_metrics(self) -> dict[str, float]:
        adjustment = self.xva.credit_adjustment
        return {"npv": self.xva.scenario.npv_t0,
                "cva": adjustment.cva, "dva": adjustment.dva,
                "fca": self.funding.fca, "fba": self.funding.fba,
                "fva": self.funding.fva}


def _raw_file(source: Path, other) -> Path:
    path = Path(other)
    if path.is_symlink() or not path.is_file() or path.resolve().parent != source.parent:
        raise ValueError("raw input file must be regular and beside ore.xml")
    return path


def price_raw_named_index_xva(
    ore_xml, *, projection_quote_file, projection_quote_specs,
    projection_curve_id: str, swaption_quote_file, swaption_quote_specs,
    convention: SwaptionConvention, kappa: float,
    credit_curveconfig_file, credit_conventions_file, credit_market_file,
    counterparty_curve_id: str, own_curve_id: str, own_obligor: str,
    funding_quote_file, observation_dates: Sequence[date],
    default_dates: Sequence[date], closeout_dates: Sequence[date],
    path_count: int, seed: int, run_id: str,
    margin_observation_dates: Sequence[date] = (),
) -> RawNamedIndexXvaRun:
    """Price one raw EURIBOR-6M swap with separate quoted market roles.

    LGM swaption calibration and coupon valuation use the same separately
    quoted projection view and EUR discount view. The projection basis is
    deterministic. The input fixtures may be synthetic quotes, but every model input is read
    from a named raw file and retains its source digest. No report field is
    synthesized for an unavailable adjustment.
    """
    source = Path(ore_xml)
    if source.is_symlink() or not source.is_file() or not run_id:
        raise ValueError("regular ore.xml and explicit run_id are required")
    source = source.resolve()
    raw_paths = tuple(_raw_file(source, path) for path in
                      (projection_quote_file, swaption_quote_file, credit_curveconfig_file,
                       credit_conventions_file, credit_market_file, funding_quote_file))
    projection_file, swaption_file, config_file, cds_conventions, cds_market, funding_file = raw_paths
    if not isinstance(convention, SwaptionConvention) or convention.model_day_count != "ACT/365F":
        raise ValueError("calibration requires ACT/365F model clock")
    request = read_request(source)
    asof = request.context.asof
    if (request.context.base_currency != "EUR" or len(request.portfolio) != 1
            or not isinstance(request.portfolio[0], Swap)):
        raise UnsupportedInputError("raw named-index XVA requires exactly one EUR swap")
    trade = request.portfolio[0]
    if (len(trade.legs) != 2 or {leg.leg_type for leg in trade.legs} != {"fixed", "float"}
            or any(leg.currency != "EUR" for leg in trade.legs)
            or next(leg for leg in trade.legs if leg.leg_type == "float").index.upper() != "EUR-EURIBOR-6M"):
        raise UnsupportedInputError("raw XVA requires one fixed and one EUR-EURIBOR-6M leg")
    if (trade.counterparty != trade.netting_set
            or trade.counterparty != counterparty_curve_id.removesuffix("-CDS")
            or own_obligor in (trade.counterparty, trade.netting_set)):
        raise ValueError("counterparty curve, legal counterparty and netting set must match; own obligor must differ")
    snapshot = load_market_snapshot(request)
    market = build_source_bound_market(request, snapshot)
    discount_id = market.provenance.get("discount:EUR", {}).get("curve_id")
    if not discount_id or set(market.discount_curves) != {"EUR"}:
        raise UnsupportedInputError("one configured EUR discount source is required")
    market, projection_diagnostics = build_raw_named_index_market(
        market, "EUR-EURIBOR-6M", projection_file, projection_quote_specs,
        projection_curve_id=projection_curve_id)
    specs = tuple(row for row in compile_cashflow_specs(
        request, index_overrides=snapshot.index_overrides) if row.pay_date > asof)
    if not specs or any(row.currency != "EUR" for row in specs):
        raise UnsupportedInputError("active EUR swap cashflows are required")
    defaults, closes = tuple(default_dates), tuple(closeout_dates)
    if len(defaults) != len(closes) or not defaults or any(a >= b for a, b in zip(defaults, closes)):
        raise ValueError("default and closeout dates must pair in increasing order")
    supplied = tuple(observation_dates) + defaults + closes + tuple(margin_observation_dates)
    if any(isinstance(day, datetime) or not isinstance(day, date) or day < asof for day in supplied):
        raise ValueError("event dates must be calendar dates on or after asof")
    events = {asof, *supplied}
    for row in specs:
        events.update(day for day in (row.fixing_date, row.accrual_start, row.accrual_end, row.pay_date)
                      if day is not None and day >= asof)
    dates = tuple(sorted(events))
    discount = build_model_clock_discount_views(market, ("EUR",), dates)["EUR"]
    projection = build_model_clock_projection_view(market, "EUR-EURIBOR-6M", dates)
    quotes = parse_ore_swaption_quotes(swaption_file, asof, tuple(swaption_quote_specs),
                                       discount, convention, projection_curve=projection)
    instruments = compile_lgm_basket(quotes, asof, discount, projection, convention)
    calibration = calibrate_lgm(instruments,
        LGMCalibrationSpec(asof, kappa, "ACT/365F", source_curve_digest(discount),
                           quadrature_order=32, bracket_steps=40,
                           projection_curve_digest=source_curve_digest(projection)),
        discount, projection_curve=projection)
    if not calibration.success:
        raise ValueError(f"raw LGM calibration failed: {calibration.status}")
    grid = SimulationGrid(dates, tuple(discount.time_from_date(day) for day in dates), "ACT/365F")
    params = to_lgm_params(calibration, simulation_curve=discount, simulation_grid=grid,
                           simulation_projection_curve=projection)
    paths = simulate(MultiCcyLgmParams({"EUR": params}, {}, ((1.,),)),
                     {"EUR": discount}, {}, grid,
                     SimulationConfig(path_count, seed, "EUR", "EUR", "LGM", run_id=run_id))
    history = {}
    for row in specs:
        if row.index and row.fixing_date <= asof:
            key = (row.index, row.fixing_date)
            fixing = market.fixings.get(key)
            if fixing is None or market.provenance.get(f"fixing:{row.index}:{row.fixing_date.isoformat()}", {}).get("origin") == "implied-from-forward-curve":
                raise UnsupportedInputError(f"missing raw observed fixing {key}")
            history[(row.trade_id, row.leg_no, row.cashflow_no)] = float(fixing)
    values = price_named_index_swap_paths(specs, paths, discount, projection, params,
                                           observed_fixings=history,
                                           index_overrides=snapshot.index_overrides)
    scenario = RawScenarioSwapRun(snapshot, market, specs, history,
                                  {"EUR": discount, "EUR-EURIBOR-6M": projection},
                                  paths, values, calibration)
    source_digest = source_curve_digest(discount)
    def credit_curve(curve_id, obligor):
        raw = parse_spread_cds_inputs(asof=asof, curve_id=curve_id,
            curveconfig_xml=config_file.read_text(),
            conventions_xml=cds_conventions.read_text(),
            market_text=cds_market.read_text(), obligor=obligor)
        configured = f"Yield/EUR/{discount_id}"
        if raw.currency != "EUR" or raw.discount_curve_id != configured:
            raise ValueError("raw CDS currency or configured discount curve differs from swap source")
        return bootstrap_spread_cds(raw,
            discount_curves={configured: ql.YieldTermStructureHandle(market.discount_curves["EUR"])},
            discount_source_digests={configured: source_digest})
    cp_curve = credit_curve(counterparty_curve_id, trade.counterparty)
    own_curve = credit_curve(own_curve_id, own_obligor)
    if cp_curve.discount_source_digest != own_curve.discount_source_digest or cp_curve.discount_source_digest != source_digest:
        raise ValueError("credit discount source differs from simulated EUR curve")
    credit = credit_inputs_on_dates(cp_curve, own_curve, (asof,) + defaults,
        counterparty_obligor=trade.counterparty, own_obligor=own_obligor,
        clock_id=cp_curve.day_count)
    xva = _assemble_uncollateralized_xva(scenario, request, credit, defaults, closes,
                                         path_count, run_id, trade.counterparty, own_obligor)
    funding_roles = tuple(FundingCurveRole(
        name=name, currency="EUR", quote_family=name,
        convention_id="EUR-ZERO-CONVENTIONS-TENOR-BASED",
        curve_day_counter="A360") for name in ("OIS", "BORROW", "LEND"))
    funding_views, funding_digests = build_raw_funding_views(
        asof=asof, quote_file=funding_file, conventions_file=request.conventions_file,
        dates=dates, roles=funding_roles)
    # ORE's FVA base curve is the selected pricing discount curve. The raw
    # funding file's OIS quote is validated by the adapter but is not a second
    # discount source for this run.
    funding_digests = {**funding_digests, "OIS": source_digest}
    fund = calculate_funding(identity=paths.identity, marks_identity=xva.marks.identity,
        numeraire_identity=xva.numeraires.identity, dates=dates,
        path_ids=paths.identity.path_ids, signed_marks=xva.marks.marks[0],
        numeraires=xva.numeraires.values, ois_curve=discount,
        borrow_curve=funding_views["BORROW"], lend_curve=funding_views["LEND"],
        counterparty_survival=cp_curve.survival(dates, obligor=trade.counterparty),
        own_survival=own_curve.survival(dates, obligor=own_obligor))
    return RawNamedIndexXvaRun(xva, cp_curve, own_curve, fund,
                               projection_diagnostics, funding_digests)
