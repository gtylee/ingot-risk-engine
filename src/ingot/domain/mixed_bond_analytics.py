"""Explicitly attributed cash-bond holdings and mixed-book LGM analytics."""
from __future__ import annotations

from dataclasses import dataclass
from ingot.domain.analytics_request import ModelConfiguration, Portfolio, ValuationSettings
from ingot.domain.context import ValuationContext
from ingot.domain.native_analytics import (
    NativeCreditConfiguration, NativeScenarioConfiguration,
)
from ingot.domain.native_lgm_validation import (
    validate_native_lgm_configuration, validate_native_lgm_derivatives,
)
from ingot.domain.financing_exposure import (
    FinancingExposureAttribution, CrossProductNettingAttestation,
    validate_financing_attributions, validate_retained_security_lots,
    validate_financing_netting_attestations,
)
from ingot.domain.trades import Swap, FXForward
from ingot.domain.validation import _text
from ingot.errors import UnsupportedAnalyticsError
from ingot.exposure.native import CounterpartyMarkAssignment, validate_credit_coverage
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import MarketConfiguration, MarketInputs
from ingot.market.native_product_inputs import NativeProductMarketInputs
from ingot.products.bond_terms import BondContract
from ingot.products.bond_forward_terms import BondForwardContract
from ingot.products.bond_repo_terms import BondRepoContract


@dataclass(frozen=True, slots=True, kw_only=True)
class BondExposureAttribution:
    """A holding's explicit reporting purpose, never inferred from its issuer/security.

    Holding sleeves report signed portfolio marks and carry no counterparty
    allocation. Envelope validation is separately labelled and requires an
    explicit source counterparty and netting-set assignment. It is not a
    claim that ownership of the bond creates derivative counterparty exposure.
    """

    trade_id: str
    purpose: str
    provenance: str
    sleeve_id: str | None = None
    counterparty: str | None = None
    netting_set: str | None = None
    security_position_id: str | None = None

    def __post_init__(self):
        for name in ("trade_id", "purpose", "provenance"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        for name in ("sleeve_id", "counterparty", "netting_set", "security_position_id"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _text(getattr(self, name), name))
        if self.purpose == "holding_sleeve":
            if self.sleeve_id is None or self.counterparty is not None or self.netting_set is not None:
                raise ValueError("holding_sleeve requires only an explicit sleeve ID")
        elif self.purpose == "ore_envelope_validation":
            if self.sleeve_id is not None or self.counterparty is None or self.netting_set is None:
                raise ValueError("ore_envelope_validation requires explicit counterparty and netting-set IDs")
        elif self.purpose == "contractual_counterparty":
            raise UnsupportedAnalyticsError("cash holdings do not create contractual counterparty exposure; bond forward/repo scenario support is required")
        else:
            raise ValueError("unsupported cash-bond attribution purpose")


def _derivative_assignments(trades) -> tuple[CounterpartyMarkAssignment, ...]:
    return tuple(CounterpartyMarkAssignment(trade_id=t.trade_id,
        netting_set=t.netting_set, counterparty=t.counterparty) for t in trades)


@dataclass(frozen=True, slots=True, kw_only=True)
class MixedAssetLgmRequest:
    """One frozen, exact-event LGM rates/FX scenario source for local holdings and derivatives.

    The ordinary derivative credit book is deliberately independent of
    holdings. Optional source-envelope validation uses a separate credit
    configuration on the ordinary derivatives/financing obligations plus
    only explicitly attributed envelope bonds. The separate contractual
    combined book is available when scoped forward/repo contracts are
    explicitly attributed. This static uncollateralized lane does not
    infer GMRA/CSA terms, model issuer default, collateral/MPOR, exercise,
    or market risk.
    """

    context: ValuationContext
    portfolio: Portfolio
    market: MarketInputs
    market_configuration: MarketConfiguration
    model: ModelConfiguration
    scenario: NativeScenarioConfiguration
    bond_attributions: tuple[BondExposureAttribution, ...]
    derivative_credit: NativeCreditConfiguration | None
    spots: tuple[FxSpotQuote, ...] = ()
    envelope_credit: NativeCreditConfiguration | None = None
    product_market: NativeProductMarketInputs = NativeProductMarketInputs()
    settings: ValuationSettings = ValuationSettings()
    financing_attributions: tuple[FinancingExposureAttribution, ...] = ()
    cross_product_netting_attestations: tuple[CrossProductNettingAttestation, ...] = ()
    contractual_credit: NativeCreditConfiguration | None = None

    def __post_init__(self):
        for value, cls in ((self.context, ValuationContext), (self.portfolio, Portfolio),
            (self.market, MarketInputs), (self.market_configuration, MarketConfiguration),
            (self.model, ModelConfiguration), (self.scenario, NativeScenarioConfiguration),
            (self.settings, ValuationSettings), (self.product_market, NativeProductMarketInputs)):
            if not isinstance(value, cls):
                raise TypeError("explicit typed mixed-asset LGM source is required")
        if self.market.index_conventions:
            raise UnsupportedAnalyticsError(
                "mixed-asset financing does not yet support a configured index registry")
        spots = validate_native_lgm_configuration(context=self.context, market=self.market,
            market_configuration=self.market_configuration, model=self.model,
            scenario=self.scenario, spots=self.spots, settings=self.settings, minimum_currencies=1)
        object.__setattr__(self, "spots", spots)
        if any(not isinstance(t, (Swap, FXForward, BondContract, BondForwardContract, BondRepoContract))
               for t in self.portfolio.trades):
            raise UnsupportedAnalyticsError(
                "mixed LGM supports local swaps, deliverable FX forwards and scoped cash bonds/financing only")
        validate_native_lgm_derivatives(trades=self.derivatives, currencies=self.model.currencies,
            projection_curves=self.market_configuration.projection_curves)
        bindings = tuple(self.bond_attributions)
        if (any(not isinstance(row, BondExposureAttribution) for row in bindings)
                or len(bindings) != len({row.trade_id for row in bindings})
                or {row.trade_id for row in bindings} != {t.trade_id for t in self.bonds}):
            raise ValueError("exactly one explicit attribution for each cash-bond trade is required")
        by_id = {row.trade_id: row for row in bindings}
        object.__setattr__(self, "bond_attributions", tuple(by_id[t.trade_id] for t in self.bonds))
        financing = validate_financing_attributions(financing_trades=self.financing_trades,
            attributions=self.financing_attributions)
        object.__setattr__(self, "financing_attributions", financing)
        validate_retained_security_lots(bond_attributions=self.bond_attributions,
            financing_attributions=financing)
        attestations = validate_financing_netting_attestations(
            derivative_assignments=self.derivative_assignments, financing_attributions=financing,
            attestations=self.cross_product_netting_attestations)
        object.__setattr__(self, "cross_product_netting_attestations", attestations)
        if (self.product_market.bond_credit or self.product_market.equities
                or self.product_market.callable_models or self.product_market.convertibles
                or self.product_market.inflation_curves or self.product_market.mbs_security):
            raise UnsupportedAnalyticsError("mixed cash-bond LGM excludes issuer default, security spread and other product markets")
        if not {row.security_id for row in self.product_market.bond_security} <= {
                t.security_id for t in (*self.bonds, *(trade.bond for trade in self.financing_trades))}:
            raise ValueError("bond security settings must refer to a selected security")
        if any(row.security_spread != 0.0 for row in self.product_market.bond_security):
            raise UnsupportedAnalyticsError("mixed cash-bond LGM excludes nonzero security spread")
        available_curves = {curve.curve_id: curve for curve in self.market.curves}
        for bond in self.bonds:
            if bond.currency not in self.model.currencies:
                raise UnsupportedAnalyticsError("cash bond must use a modeled currency")
            if bond.credit_curve_id is not None:
                raise UnsupportedAnalyticsError("cash-bond issuer default is unsupported in mixed LGM")
            if bond.reference_curve_id != self.model.model_discount_curves[bond.currency]:
                raise UnsupportedAnalyticsError("cash-bond reference curve must bind the selected model discount curve")
            if bond.income_curve_id is not None and (
                    bond.income_curve_id not in available_curves
                    or available_curves[bond.income_curve_id].currency != bond.currency):
                raise ValueError("explicit cash-bond income curve must exist in its local currency")
            if any(index not in self.market_configuration.projection_curves for index in bond.floating_indices):
                raise ValueError("cash-bond named index must bind an explicit projection curve")
        for trade in self.financing_trades:
            bond = trade.bond
            if bond.currency not in self.model.currencies:
                raise UnsupportedAnalyticsError("financing security must use a modeled currency")
            # A distinct reference, financing/income or payoff curve may
            # share the currency's LGM state; each selected physical
            # curve ID must nevertheless bind an actual local curve.
            roles = {bond.income_curve_id}
            if isinstance(trade, BondForwardContract):
                roles.update((bond.reference_curve_id, trade.discount_curve_id))
            elif trade.include_security_leg:
                roles.add(bond.reference_curve_id)
            for role in roles:
                if role not in available_curves or available_curves[role].currency != bond.currency:
                    raise ValueError("financing yield-curve role must bind an explicit local dated curve")
            if isinstance(trade, BondRepoContract) and trade.cash_leg.index_name is not None:
                if trade.cash_leg.index_name not in self.market_configuration.projection_curves:
                    raise ValueError("repo financing index requires an explicit projection curve")
        validate_credit_coverage(credit=self.derivative_credit, assignments=self.derivative_assignments,
            asof=self.context.asof)
        if self.financing_trades:
            validate_credit_coverage(credit=self.contractual_credit, assignments=self.contractual_assignments,
                asof=self.context.asof)
            if self.derivative_credit is not None:
                rows = {row.netting_set: row for row in self.contractual_credit.netting_sets}
                if any(rows[row.netting_set] != row for row in self.derivative_credit.netting_sets):
                    raise ValueError("contractual credit must preserve selected derivative net credit exactly")
        elif self.contractual_credit is not None:
            raise ValueError("contractual financing credit requires explicitly attributed financing trades")
        if not self.envelope_bonds and self.envelope_credit is not None:
            raise ValueError("envelope credit is only permitted with explicit envelope bond assignments")
        if self.envelope_bonds:
            validate_credit_coverage(credit=self.envelope_credit, assignments=self.envelope_assignments,
                asof=self.context.asof)

    @property
    def derivatives(self) -> tuple[Swap | FXForward, ...]:
        return tuple(t for t in self.portfolio.trades if isinstance(t, (Swap, FXForward)))

    @property
    def bonds(self) -> tuple[BondContract, ...]:
        return tuple(t for t in self.portfolio.trades if isinstance(t, BondContract))

    @property
    def financing_trades(self) -> tuple[BondForwardContract | BondRepoContract, ...]:
        return tuple(t for t in self.portfolio.trades if isinstance(t, (BondForwardContract, BondRepoContract)))

    @property
    def envelope_bonds(self) -> tuple[BondExposureAttribution, ...]:
        return tuple(row for row in self.bond_attributions if row.purpose == "ore_envelope_validation")

    @property
    def derivative_assignments(self) -> tuple[CounterpartyMarkAssignment, ...]:
        return _derivative_assignments(self.derivatives)

    @property
    def contractual_assignments(self) -> tuple[CounterpartyMarkAssignment, ...]:
        if not self.financing_attributions:
            return ()
        assignments = self.derivative_assignments + tuple(row.assignment for row in self.financing_attributions)
        by_id = {row.trade_id: row for row in assignments}
        return tuple(by_id[t.trade_id] for t in self.portfolio.trades if t.trade_id in by_id)

    @property
    def envelope_assignments(self) -> tuple[CounterpartyMarkAssignment, ...]:
        # Retain portfolio row order even if callers interleave bonds and swaps.
        contractual = self.contractual_assignments if self.financing_attributions else self.derivative_assignments
        assignments = contractual + tuple(CounterpartyMarkAssignment(
            trade_id=row.trade_id, netting_set=row.netting_set, counterparty=row.counterparty)
            for row in self.envelope_bonds)
        by_id = {row.trade_id: row for row in assignments}
        return tuple(by_id[t.trade_id] for t in self.portfolio.trades if t.trade_id in by_id)
