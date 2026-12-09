"""Immutable selected physical stress axes, independent of a pricing optimizer."""
from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from types import MappingProxyType
from typing import Mapping, Sequence

from ingot.domain.analytics_request import Portfolio
from ingot.domain.risk_objective import RiskAxis
from ingot.market_graph.cache import stable_digest
from ingot.risk_factors import RiskFactorKey, RiskFactorRegistry

from .limits import StressFactorMetadata, currency, family_for, finite_number, text


_MARKET_TOKEN = object()


def portfolio_identity(portfolio: Portfolio) -> str:
    if type(portfolio) is not Portfolio:
        raise TypeError("stress requires a typed INGOT Portfolio")
    return stable_digest(portfolio)


def _validate_independent_fx_axis(axis: RiskAxis) -> None:
    """Use one independently shockable FX edge per currency-tree connection.

    A reciprocal/same pair or redundant cross creates a cycle whose edges
    cannot be shocked independently while preserving spot identities.
    Deriving dependent FX levels belongs to the exact repricing adapter.
    """
    components: dict[str, str] = {}

    def root(ccy: str) -> str:
        while components.setdefault(ccy, ccy) != ccy:
            ccy = components[ccy]
        return ccy

    edges = set()
    for definition in axis.definitions:
        if definition.key.kind != "FX_SPOT":
            continue
        family_for(definition)  # enforce an oriented quote-per-base physical unit
        base, quote = definition.key.qualifier.split("/")
        undirected = frozenset((base, quote))
        if undirected in edges:
            raise ValueError("duplicate or reciprocal FX spot edge in active stress axis")
        left, right = root(base), root(quote)
        if left == right:
            raise ValueError("redundant cross creates a cycle in active FX stress axis")
        edges.add(undirected)
        components[left] = right


def _validate_curve_representations(axis: RiskAxis) -> None:
    """Do not independently shock a native curve recipe and its own output.

    Foreign adapter identities other than these canonical native keys are
    interpreted by their exact callback, not guessed from a curve name.
    """
    quote_curves = {item.key.qualifier for item in axis.definitions
                    if item.key.kind == "CURVE_QUOTE"}
    node_curves = {item.key.qualifier for item in axis.definitions
                   if item.key.kind == "ZERO_RATE"}
    overlap = quote_curves & node_curves
    if overlap:
        raise ValueError(
            f"cannot independently stress calibration quotes and built zero nodes for the same curve: "
            f"{tuple(sorted(overlap))!r}")


@dataclass(frozen=True, slots=True)
class StressMarket:
    """Explicit factor universe and base market selected for one portfolio.

    Build from registry and declared trade dependencies, or the authenticated
    native exact-plan preparer. This is not a new pricing market. Raw quote
    and built node definitions retain their original physical source IDs.
    """
    portfolio_identity: str
    trade_ids: tuple[str, ...]
    risk_axis: RiskAxis
    base_values: Mapping[RiskFactorKey, float]
    metadata: Mapping[RiskFactorKey, StressFactorMetadata]
    reporting_currency: str
    provenance: str
    dependency_mode: str
    trade_factors: Mapping[str, tuple[RiskFactorKey, ...]] | None
    pricing_plan_identity: str | None
    _token: InitVar[object] = None
    identity: str = field(init=False)

    def __post_init__(self, _token):
        if _token is not _MARKET_TOKEN:
            raise TypeError("use StressMarket.from_registry or prepare_batched_stress_market")
        if (type(self.risk_axis) is not RiskAxis or not self.trade_ids
                or len(set(self.trade_ids)) != len(self.trade_ids)
                or not isinstance(self.base_values, Mapping)
                or not isinstance(self.metadata, Mapping)
                or set(self.base_values) != set(self.risk_axis.keys)
                or not set(self.metadata) <= set(self.risk_axis.keys)):
            raise ValueError("stress market must bind the full selected physical axis")
        if any(type(key) is not RiskFactorKey for key in (*self.base_values, *self.metadata)):
            raise TypeError("stress market requires exact RiskFactorKey mapping keys")
        _validate_independent_fx_axis(self.risk_axis)
        _validate_curve_representations(self.risk_axis)
        key_order = self.risk_axis.keys
        levels = MappingProxyType({
            key: finite_number(self.base_values[key], "base physical level") for key in key_order
        })
        metadata = MappingProxyType({
            key: self.metadata[key] if key in self.metadata else StressFactorMetadata()
            for key in key_order
        })
        if any(type(value) is not StressFactorMetadata for value in metadata.values()):
            raise TypeError("stress metadata requires explicit typed factor labels")
        ccy = currency(self.reporting_currency)
        provenance = text(self.provenance, "stress market provenance")
        object.__setattr__(self, "base_values", levels)
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "reporting_currency", ccy)
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "identity", stable_digest((
            "stress-market-v1", self.portfolio_identity, self.trade_ids, self.risk_axis.identity,
            tuple(levels.values()), metadata, ccy, provenance, self.dependency_mode,
            self.trade_factors, self.pricing_plan_identity,
        )))

    @classmethod
    def from_registry(
        cls, *, portfolio: Portfolio, registry: RiskFactorRegistry,
        base_values: Mapping[RiskFactorKey, float],
        trade_factors: Mapping[str, Sequence[RiskFactorKey]],
        reporting_currency: str, provenance: str,
        metadata: Mapping[RiskFactorKey, StressFactorMetadata] | None = None,
    ) -> StressMarket:
        """Use the union of deliberately declared trade-to-factor dependencies.

        Every live trade is present in the declaration. An empty dependency
        tuple is an explicit caller declaration of a constant trade. This
        method does not infer or attest product pricing dependencies; a
        pricing adapter must authenticate its own source against this axis.
        Registry-defined order is used; unknown/extra/aliased keys reject.
        """
        identity = portfolio_identity(portfolio)
        if type(registry) is not RiskFactorRegistry:
            raise TypeError("stress market requires the existing RiskFactorRegistry")
        trade_ids = tuple(trade.trade_id for trade in portfolio.trades)
        if not isinstance(trade_factors, Mapping) or set(trade_factors) != set(trade_ids):
            raise ValueError("declare factor dependencies for each exact portfolio trade ID")
        dependencies = {}
        selected = set()
        for trade_id in trade_ids:
            keys = tuple(trade_factors[trade_id])
            if any(type(key) is not RiskFactorKey for key in keys) or len(keys) != len(set(keys)):
                raise ValueError(f"declare unique typed factor keys for trade {trade_id!r}")
            for key in keys:
                registry.resolve(key)  # exact lookup, no partial/alias inference
            dependencies[trade_id] = keys
            selected.update(keys)
        definitions = tuple(registry.resolve(key) for key in registry.keys if key in selected)
        return cls(
            portfolio_identity=identity, trade_ids=trade_ids, risk_axis=RiskAxis(definitions),
            base_values=base_values, metadata={} if metadata is None else metadata,
            reporting_currency=reporting_currency, provenance=provenance,
            dependency_mode="explicit_trade_factor_declaration",
            trade_factors=MappingProxyType(dependencies), pricing_plan_identity=None,
            _token=_MARKET_TOKEN,
        )

    def assert_portfolio(self, portfolio: Portfolio) -> None:
        if portfolio_identity(portfolio) != self.portfolio_identity:
            raise ValueError("stress market belongs to a different exact portfolio source")


def _market_from_exact_plan(portfolio: Portfolio, plan, *, metadata, provenance) -> StressMarket:
    # Called only by the public preparer that actually compiles the passed
    # portfolio. Existing compiled plan axes alone cannot authenticate
    # arbitrary same-ID portfolio economics.
    trade_ids = tuple(trade.trade_id for trade in portfolio.trades)
    if trade_ids != plan.trade_ids:
        raise ValueError("exact compiled plan trade order differs from source")
    return StressMarket(
        portfolio_identity=portfolio_identity(portfolio), trade_ids=trade_ids,
        risk_axis=plan.risk_axis, base_values=dict(zip(plan.factor_keys, plan.base_values, strict=True)),
        metadata={} if metadata is None else metadata,
        reporting_currency=plan.reporting_currency, provenance=provenance,
        dependency_mode="compiled_native_exact_plan",
        trade_factors=None, pricing_plan_identity=plan.identity,
        _token=_MARKET_TOKEN,
    )


__all__ = ["StressMarket"]
