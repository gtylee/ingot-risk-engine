"""Bind a research surrogate to existing deterministic resolved-price kernels."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from collections.abc import Sequence

import numpy as np

from ingot.domain.risk_objective import RiskAxis, RiskObjective
from ingot.market_risk.empirical_tail import contains_masked_array
from ingot.market_risk.exact_reference import run_exact_market_risk
from ingot.market_risk.shocks import MarketShockBatch
from ingot.numerical.backend import NumericalBackend
from ingot.numerical.differentiate import differentiate_scalar
from ingot.numerical.resolved_swap import ResolvedSwapNpv, evaluate_swap_npv
from ingot.numerical.resolved_fx_forward import ResolvedFxForwardNpv, evaluate_fx_forward_npv
from ingot.numerical.resolved_capfloor import ResolvedCapFloorNpv, evaluate_capfloor_npv
from ingot.numerical.tensor_contracts import GradientResult
from ingot.sensitivity.repricing import ScenarioValuation

ResolvedNpv = ResolvedSwapNpv | ResolvedFxForwardNpv | ResolvedCapFloorNpv


def _price(plan, backend, values):
    if isinstance(plan, ResolvedSwapNpv):
        return backend.sum(evaluate_swap_npv(plan, backend=backend, zero_rates=values))
    if isinstance(plan, ResolvedFxForwardNpv):
        return evaluate_fx_forward_npv(plan, backend=backend, factor_values=values)
    return evaluate_capfloor_npv(plan, backend=backend, factor_values=values)


def _remember(inventory, key, value, label):
    if key in inventory and inventory[key] != value:
        raise ValueError(f"resolved plans disagree on {label}: {key!r}")
    inventory[key] = value


@dataclass(frozen=True, slots=True)
class ResolvedSurrogateBook:
    """Same-reporting-currency deterministic IRS/FX/flat-optionlet-vol book.

    All cashflow/pricing geometry originates in the established resolved AAD
    plans. The source-built exact scalar evaluator and actual aggregate Torch
    gradient use those same kernels. No quote bootstrap, nonlocal swap
    conversion, model recalibration, stochastic path, or nonlinear bond AAD.
    Normal optionlets only: shifted-Black scenarios require a separate
    shifted-forward domain check before proxy selection.
    """

    plans: tuple[ResolvedNpv, ...]
    risk_axis: RiskAxis = field(init=False)
    base_values: tuple[float, ...] = field(init=False)
    identity: str = field(init=False)
    base_npv: float = field(init=False)
    trade_ids: tuple[str, ...] = field(init=False)
    _positions: tuple[tuple[int, ...], ...] = field(init=False, repr=False)

    def __post_init__(self):
        if contains_masked_array(self.plans):
            raise ValueError("resolved plans must not contain masked arrays")
        plans = tuple(self.plans)
        if not plans or any(not isinstance(p, (ResolvedSwapNpv, ResolvedFxForwardNpv,
                                                 ResolvedCapFloorNpv)) for p in plans):
            raise TypeError("resolved swap, deliverable FX or flat-vol cap/floor plans required")
        first = plans[0].selection
        factors, curves, roles, quotes, fixings = {}, {}, {}, {}, {}
        ids = []
        for p in plans:
            sel = p.selection
            if (sel.asof != first.asof or sel.valuation_currency != first.valuation_currency
                    or sel.market_configuration != first.market_configuration
                    or sel.measure != "deterministic_present_value"):
                raise ValueError("all resolved plans need one source market, asof and reporting currency")
            for curve_id, digest in sel.curve_sources:
                _remember(curves, curve_id, digest, "physical curve snapshot")
            for b in sel.curve_bindings:
                _remember(roles, (b.currency, b.role, b.index), b.curve_id, "named curve role")
            if isinstance(p, ResolvedSwapNpv):
                values = p.zero_rates
                ids.extend(p.trade_ids)
                for f in p.cashflows:
                    if f.fixing_source == "historical":
                        _remember(fixings, (f.projection_index, f.fixing_date),
                                  f.observed_fixing, "historical fixing")
            else:
                values = p.factor_values
                ids.append(p.trade.trade_id)
                quote = p.spot if isinstance(p, ResolvedFxForwardNpv) else p.quote
                _remember(quotes, quote.definition.key, quote, "physical source quote")
                if isinstance(p, ResolvedCapFloorNpv):
                    if p.quote.model != "normal":
                        raise ValueError("surrogate optionlets require normal volatility; "
                                         "shifted-Black scenario domain not supported")
                    for f in p.optionlets:
                        if f.observed_fixing is not None:
                            _remember(fixings, (p.quote.index, f.fixing), f.observed_fixing,
                                      "historical fixing")
            for definition, value in zip(sel.risk_axis.definitions, values, strict=True):
                _remember(factors, definition.key, (definition, value), "physical factor")
        if len(set(ids)) != len(ids):
            raise ValueError("resolved surrogate book trade IDs must be unique")
        # Same built-rate-before-spot convention as the batched linear route.
        keys = sorted(factors, key=lambda k: (k.kind != "ZERO_RATE", k.sort_key))
        axis = RiskAxis(tuple(factors[k][0] for k in keys))
        base = tuple(float(factors[k][1]) for k in keys)
        pairs = [frozenset(k.qualifier.split("/")) for k in keys if k.kind == "FX_SPOT"]
        if len(set(pairs)) != len(pairs):
            raise ValueError("opposite spot orientations are not independent physical factors")
        index = {key: j for j, key in enumerate(keys)}
        object.__setattr__(self, "plans", plans)
        object.__setattr__(self, "risk_axis", axis)
        object.__setattr__(self, "base_values", base)
        object.__setattr__(self, "trade_ids", tuple(ids))
        object.__setattr__(self, "_positions", tuple(
            tuple(index[k] for k in p.risk_axis.keys) for p in plans))
        payload = repr(("resolved-surrogate-v1", axis.identity, base, tuple(p.identity for p in plans)))
        object.__setattr__(self, "identity", sha256(payload.encode()).hexdigest())
        object.__setattr__(self, "base_npv", self._price_row(np.asarray(base)).npv)

    @property
    def reporting_currency(self):
        return self.plans[0].selection.valuation_currency

    def _aggregate(self, backend, values):
        components = tuple(
            _price(p, backend, backend.gather(values, positions))
            for p, positions in zip(self.plans, self._positions, strict=True))
        return backend.sum(backend.stack(components))

    def differentiate(self, *, device: str = "cpu") -> GradientResult:
        """Actual first derivative of this exact source book, not a fitted delta."""
        backend = NumericalBackend.torch(device)
        import torch
        if torch.is_inference_mode_enabled():
            raise ValueError("AAD cannot run inside torch inference mode")
        with torch.enable_grad():
            leaves = tuple(backend.array(v, requires_grad=True) for v in self.base_values)
            objective = self._aggregate(backend, backend.stack(leaves))
            pv = backend.materialize(objective)[0]
            if not np.isclose(pv, self.base_npv, rtol=1e-12, atol=1e-7):
                raise ValueError("Torch AAD anchor disagrees with exact NumPy pricing")
            return differentiate_scalar(
                objective, leaves, axis=self.risk_axis, backend=backend,
                objective=RiskObjective("portfolio_npv", "currency_amount",
                                        "deterministic_present_value", "frozen_market",
                                        "pathwise", self.reporting_currency))

    def validate_batch(self, batch: MarketShockBatch) -> None:
        if not isinstance(batch, MarketShockBatch) or batch.measure != "P":
            raise TypeError("typed P-measure shock batch required")
        if self.reporting_currency != batch.reporting_currency or self.risk_axis != batch.risk_axis:
            raise ValueError("shock batch denomination or complete physical axis differs from resolved book")
        if np.asarray(self.base_values, dtype="<f8").tobytes() != batch.base_array.astype("<f8").tobytes():
            raise ValueError("shock batch base levels differ from the exact resolved source")

    def _validate_levels(self, rows: np.ndarray) -> None:
        positive = tuple(j for j, k in enumerate(self.risk_axis.keys)
                         if k.kind in {"FX_SPOT", "OPTIONLET_VOLATILITY"})
        if positive and np.any(rows[:, positive] <= 0.):
            raise ValueError("exact source requires strictly positive spot and flat optionlet volatility")

    def _price_row(self, values: np.ndarray) -> ScenarioValuation:
        backend = NumericalBackend.numpy()
        pv = float(self._aggregate(backend, values))
        receipt = sha256(self.identity.encode() + values.astype("<f8", copy=False).tobytes()).hexdigest()
        return ScenarioValuation(pv, receipt)

    def exact_risk(self, batch: MarketShockBatch, confidence_levels=(.99, .999)):
        """Full independent exact scalar reference on the same source book."""
        self.validate_batch(batch)
        if contains_masked_array(confidence_levels):
            raise ValueError("confidence levels must not contain masked arrays")
        return run_exact_market_risk(
            batch, lambda values: self._price_row(np.asarray(
                [values[k] for k in self.risk_axis.keys], dtype=np.float64)),
            confidence_levels)

    def exact_losses(self, batch: MarketShockBatch, scenario_ids: Sequence[str]) -> np.ndarray:
        """Price selected IDs in requested order, preserving exact base anchor."""
        self.validate_batch(batch)
        if (isinstance(scenario_ids, (str, bytes, set, frozenset, dict))
                or contains_masked_array(scenario_ids)):
            raise ValueError("requested scenarios must be an ordered sequence without masks")
        ids = tuple(scenario_ids)
        lookup = {name: j for j, name in enumerate(batch.scenario_ids)}
        if not ids or len(ids) != len(set(ids)) or any(name not in lookup for name in ids):
            raise ValueError("requested scenarios must identify unique source rows")
        losses = np.asarray([
            self.base_npv - self._price_row(batch.scenario_value_matrix((lookup[name],))[0]).npv
            for name in ids], dtype=np.float64)
        if not np.isfinite(losses).all():
            raise ValueError("exact source scenario loss must be finite")
        return losses
