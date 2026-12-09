"""Deterministic discounting for established bond repos.

ORE's DiscountingBondRepoEngine values a financing cash leg containing
coupons and final principal plus the underlying cash bond when
IncludeSecurityLeg is true. This is a position (security plus liability),
not an initial-plus-final securities exchange on a forward-starting repo.
The repo discount curve is the bond's explicit income curve; its
contractual financing rate is independently provided by ScheduleTerms.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from math import fsum, isfinite

from ingot.cashflows.ore_swap import PreparedSwapLegGeometry, SwapLegInput, evaluate_ore_swap_leg
from ingot.cashflows.schedules import ScheduleTerms
from ingot.conventions.indices import resolve_index
from ingot.domain.validation import _text
from ingot.market.native_inputs import MarketInputs
from ingot.products.bond import _df, _discount_curve, _selected_curve, price_bond
from ingot.products.bond_financing import require_financed_bond
from ingot.products.bond_terms import BondContract, BondPrice


@dataclass(frozen=True, slots=True)
class BondRepoContract:
    """Established repo financing with explicit notional, rate and direction.

    Cash leg is an ordinary fixed, IBOR or compounded overnight schedule.
    Its payer receives the security and owes principal + interest; the
    receiver is the opposite position. Final principal is added automatically
    as in ORE, so exchange flags are prohibited. Cash proceeds (including a
    negotiated haircut) enter as cash notional, not inferred from today's bond.
    """

    trade_id: str
    bond: BondContract
    cash_leg: ScheduleTerms
    include_security_leg: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "trade_id", _text(self.trade_id, "bond repo trade ID"))
        require_financed_bond(self.bond)
        terms = self.cash_leg
        if not isinstance(terms, ScheduleTerms):
            raise TypeError("repo cash leg requires explicit ScheduleTerms")
        if (terms.notional_initial_exchange or terms.notional_final_exchange
                or terms.notional_payment_lag):
            raise ValueError("repo owns final principal; leg exchanges are prohibited")
        if terms.fixed_rate is not None and terms.spread:
            raise ValueError("fixed repo rate cannot carry a floating spread")
        if terms.index_name is not None and resolve_index(terms.index_name).currency != self.bond.currency:
            raise ValueError("repo financing index currency differs from security currency")
        if terms.start < self.bond.issue_date or terms.end >= self.bond.maturity_date:
            raise ValueError("repo cash schedule must lie within the bond lifetime")
        if type(self.include_security_leg) is not bool:
            raise ValueError("include_security_leg must be explicit")

    @property
    def currency(self) -> str:
        return self.bond.currency


@dataclass(frozen=True, slots=True)
class BondRepoCashflow:
    payment_date: date
    flow_type: str
    signed_amount: float
    discount_factor: float
    signed_npv: float
    coupon_rate: float | None
    accrual_start: date | None
    accrual_end: date | None
    fixing_source: str | None


@dataclass(frozen=True, slots=True)
class BondRepoPrice:
    trade_id: str
    currency: str
    asof: date
    maturity_date: date
    cash_notional: float
    cash_leg_npv: float
    security_leg_npv: float
    include_security_leg: bool
    signed_npv: float
    financing_cashflows: tuple[BondRepoCashflow, ...]
    underlying_price: BondPrice
    financing_curve_identity: str
    financing_projection_curve_identity: str | None


def price_bond_repo(
    contract: BondRepoContract,
    market: MarketInputs,
    *,
    bond_projection_curve_ids: Mapping[str, str] | None = None,
    cash_projection_curve_id: str | None = None,
    security_spread: float = 0.0,
    spread_on_income_curve: bool = True,
    today_fixing: str = "historical",
    use_at_par_coupons_curves: bool = True,
    use_at_par_coupons_trades: bool = True,
) -> BondRepoPrice:
    """Value only remaining payments of an established repo.

    Funding discount curve does not inherit the security spread; the bond's
    reference/income spread convention is separate. Security leg valuation
    is returned even for cash-only positions. No initial cash/security
    exchange, accrual-only repo valuation or re-margining process is inferred.
    """
    if type(contract) is not BondRepoContract or not isinstance(market, MarketInputs):
        raise TypeError("BondRepoContract and MarketInputs required")
    terms = contract.cash_leg
    bond = contract.bond
    geometry = PreparedSwapLegGeometry(terms)
    maturity = geometry.coupons[-1].payment_date
    if not geometry.coupons[0].accrual_start <= market.asof < maturity:
        raise ValueError("repo requires established, unexpired financing")
    if (terms.index_name is None) != (cash_projection_curve_id is None):
        raise ValueError("floating repo requires a separate explicit financing projection curve")
    security = price_bond(
        contract=bond, market=market, projection_curve_ids=bond_projection_curve_ids,
        security_spread=security_spread, spread_on_income_curve=spread_on_income_curve,
        today_fixing=today_fixing, include_reference_date_flows=False,
        use_at_par_coupons_curves=use_at_par_coupons_curves,
        use_at_par_coupons_trades=use_at_par_coupons_trades,
    )
    if maturity >= security.maturity_date:
        raise ValueError("repo repayment must precede underlying final payment")
    income = _selected_curve(market, bond.income_curve_id, bond.currency)
    financing_curve = _discount_curve(income, 0.0)
    projection = (_selected_curve(market, cash_projection_curve_id, bond.currency)
                  if terms.index_name is not None else None)
    projections = {} if projection is None else {terms.index_name: projection}
    coupon_numbers = tuple(row.number for row in geometry.coupons if row.payment_date > market.asof)
    rows = evaluate_ore_swap_leg(
        leg=SwapLegInput(trade_id=contract.trade_id, leg_number=1, currency=bond.currency, terms=terms),
        asof=market.asof, global_fixings=market.fixings,
        discount_curve=income, projection_curves=projections, today_fixing=today_fixing,
        coupon_numbers=coupon_numbers, include_settled_payment=False,
        use_at_par_coupons_curves=use_at_par_coupons_curves,
        use_at_par_coupons_trades=use_at_par_coupons_trades, prepared_geometry=geometry,
    )
    flows = []
    for row in rows:
        df = _df(financing_curve, row.payment_date)
        flows.append(BondRepoCashflow(
            row.payment_date, row.flow_type, row.signed_amount, df, row.signed_amount * df,
            row.coupon_rate, row.accrual_start, row.accrual_end, row.fixing_source,
        ))
    cash_sign = -1.0 if terms.payer else 1.0
    principal = cash_sign * terms.notional
    df = _df(financing_curve, maturity)
    flows.append(BondRepoCashflow(maturity, "PrincipalRepayment", principal, df,
                                 principal * df, None, None, None, None))
    cash_npv = fsum(row.signed_npv for row in flows)
    security_npv = -cash_sign * security.signed_npv
    npv = cash_npv + (security_npv if contract.include_security_leg else 0.0)
    if not all(isfinite(value) for value in (cash_npv, security_npv, npv)):
        raise ValueError("repo monetary values must be finite")
    return BondRepoPrice(
        trade_id=contract.trade_id, currency=bond.currency, asof=market.asof,
        maturity_date=maturity, cash_notional=terms.notional, cash_leg_npv=cash_npv,
        security_leg_npv=security_npv, include_security_leg=contract.include_security_leg,
        signed_npv=npv, financing_cashflows=tuple(flows), underlying_price=security,
        financing_curve_identity=income.source_identity,
        financing_projection_curve_identity=projection.source_identity if projection is not None else None,
    )


__all__ = ["BondRepoContract", "BondRepoPrice", "BondRepoCashflow", "price_bond_repo"]
