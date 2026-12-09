"""Bounded, backend-neutral net-only valuation of compressed source coefficients."""
from __future__ import annotations

from contextlib import nullcontext
from collections import defaultdict
from math import isfinite

import numpy as np

from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.numerical.backend import NumericalBackend
from ingot.scenario_pricing.lgm_conditional_bonds import _discount_at
from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.simulation.lgm import LGM1F, lgm_conditional_bond_value


class _DirectMarketRows:
    """Evaluate native exact-event LGM curve coordinates in vectorized rows.

    The ordinary native market remains the source of paths and curve roles.
    Its common conditional bond and simple-forward formulas are used in
    NumPy or actual optional CPU Torch, never a different model.
    """

    def __init__(self, market: LgmScenarioMarket, backend: NumericalBackend, workspace_bytes: int):
        if market.conditional_curve_grid is not None:
            raise ValueError("compressed native pricing requires exact native dated curves, not ORE moving-tenor curves")
        if backend.identity.device != "cpu" or backend.identity.name not in {"numpy", "torch"}:
            raise ValueError("compressed native pricing supports CPU float64 NumPy or Torch")
        self.market, self.backend = market, backend
        self.torch = backend.identity.name == "torch"
        if self.torch:
            import torch
            self.module = torch
        else:
            self.module = np
        self.paths = len(market.paths.path_ids)
        self.width = max(1, workspace_bytes // (self.paths * 8 * 8))
        self.roles = {}
        for binding in (*market.discount_curves.values(), *market.projection_curves.values()):
            key = (binding.currency, binding.reference)
            if self.roles.setdefault(key, binding.curve) is not binding.curve:
                raise ValueError("one native source curve reference cannot bind different objects")
        self.models = {ccy: LGM1F(params) for ccy, params in market.spec.rate_params}
        self._discounts = {}
        self._h = {}
        self._zeta = {}

    def _source_discount(self, role, day, time):
        # Native dated source depends on calendar date, not the process clock.
        key = role, day
        if key not in self._discounts:
            self._discounts[key] = _discount_at(self.roles[role], day, time)
        return self._discounts[key]

    def _model_h(self, currency, time):
        key = currency, time
        if key not in self._h:
            self._h[key] = self.models[currency].H(time)
        return self._h[key]

    def _model_zeta(self, currency, time):
        key = currency, time
        if key not in self._zeta:
            self._zeta[key] = self.models[currency].zeta(time)
        return self._zeta[key]

    def stack(self, values):
        return self.module.stack(tuple(values))

    def zeros(self, shape):
        return self.module.zeros(shape, dtype=self.module.float64)

    def sum_rows(self, values):
        return values.sum(dim=0) if self.torch else values.sum(axis=0)

    def _constant(self, values):
        return self.backend.array(values)

    def bonds(self, valuation, requests):
        """All unique source conditional bonds needed by one valuation row."""
        grouped = defaultdict(list)
        for ccy, ref, maturity in dict.fromkeys(requests):
            grouped[(ccy, ref)].append(maturity)
        output = {}
        coordinates = {}
        for role, maturities in grouped.items():
            currency, reference = role
            if role not in self.roles:
                raise ValueError("compressed pricing shape references an unavailable source role")
            for first in range(0, len(maturities), self.width):
                selected = maturities[first:first+self.width]
                nonzero, discounts, hs = [], [], []
                for maturity in selected:
                    coordinate = currency, maturity
                    if coordinate not in coordinates:
                        coordinates[coordinate] = self.market._coordinates(currency, valuation, maturity)
                    row, t, end = coordinates[coordinate]
                    if end == t:
                        output[(currency, reference, maturity)] = self.module.ones(self.paths, dtype=self.module.float64)
                    else:
                        nonzero.append(maturity)
                        discounts.append(self._source_discount(role, maturity, end))
                        hs.append(self._model_h(currency, end))
                if not nonzero:
                    continue
                state = self._constant(np.array(self.market.paths.rate_states[currency][row], copy=True))[None, :]
                values = lgm_conditional_bond_value(
                    self._source_discount(role, valuation, t), self._constant(discounts)[:, None],
                    self._model_h(currency, t), self._constant(hs)[:, None],
                    self._model_zeta(currency, t), state, exp_fn=self.module.exp)
                self.backend.validate_positive(values)
                output.update(((currency, reference, maturity), vector)
                              for maturity, vector in zip(nonzero, values, strict=True))
        return output

    def forwards(self, requests, bonds):
        """Exact named index simple rates, evaluated once per distinct source period."""
        result = {}
        for currency, index, reference, fixing, start, maturity, accrual in dict.fromkeys(requests):
            binding = self.market.projection_curves[index]
            if binding.reference != reference or binding.currency != currency:
                raise ValueError("compressed index identity differs from selected projection role")
            key = currency, index, reference, fixing, start, maturity, accrual
            result[key] = simple_forward_from_discounts(bonds[(currency, reference, start)],
                bonds[(currency, reference, maturity)], accrual)
        return result

    def conversion(self, currency, valuation):
        if currency == self.market.measure_currency:
            return 1.0
        return self._constant(np.array(self.market.fx_spot(currency, self.market.measure_currency, valuation), copy=True))

    def materialize(self, values):
        self.backend.validate(values)
        return values.detach().cpu().numpy() if self.torch else values


def _rate_key(key):
    return (key.currency, key.index, key.projection_curve, key.fixing_date,
            key.index_value_date, key.index_maturity_date, key.index_accrual)


def _live_shapes(pricing_buckets, netting_sets):
    groups = defaultdict(list)
    nets = set(netting_sets)
    for bucket in pricing_buckets:
        if bucket.key.netting_set not in nets:
            raise ValueError("compressed pricing shape falls outside the legal netting assignment")
        if bucket.constant or bucket.rate_slope:
            groups[(bucket.key.netting_set, bucket.key.currency)].append(bucket)
    return {group: tuple(sorted(rows, key=lambda b: b.key.payment_date)) for group, rows in groups.items()}


def price_compressed_net_marks(market: LgmScenarioMarket, pricing_buckets, netting_sets,
                               *, backend: NumericalBackend, workspace_bytes: int=64*1024**2):
    """Actual net-only [netting_set,path,date] values; no trade/bucket mark cube."""
    if type(workspace_bytes) is not int or workspace_bytes < 1024**2:
        raise ValueError("compressed pricing workspace must be at least 1 MiB")
    rows = _DirectMarketRows(market, backend, workspace_bytes)
    nets = tuple(netting_sets)
    targets = {net: i for i, net in enumerate(nets)}
    if not nets or len(targets) != len(nets):
        raise ValueError("compressed pricing requires unique legal netting sets")
    dates = market.paths.grid.calendar_dates
    result = rows.zeros((len(nets), rows.paths, len(dates)))
    groups = _live_shapes(pricing_buckets, nets)
    fixed_rates = {}
    context = rows.module.no_grad() if rows.torch else nullcontext()
    with context:
        for row, day in enumerate(dates):
            live = {group: tuple(b for b in buckets if b.key.payment_date > day)
                    for group, buckets in groups.items()}
            bonds, forwards = [], []
            for buckets in live.values():
                for bucket in buckets:
                    key = bucket.key
                    binding = market.discount_curves[key.currency]
                    if binding.reference != key.discount_curve:
                        raise ValueError("compressed discount role differs from the source market")
                    bonds.append((key.currency, key.discount_curve, key.payment_date))
                    if bucket.rate_slope:
                        projection = market.projection_curves[key.index]
                        if projection.reference != key.projection_curve or projection.currency != key.currency:
                            raise ValueError("compressed named projection role differs from source market")
                        rate_key = _rate_key(key)
                        if key.fixing_date < day:
                            if rate_key not in fixed_rates:
                                raise ValueError("compressed future fixing must be captured on its exact event date")
                        else:
                            forwards.append(rate_key)
                            bonds.extend(((key.currency, key.projection_curve, key.index_value_date),
                                          (key.currency, key.projection_curve, key.index_maturity_date)))
            discounts = rows.bonds(day, bonds)
            rates = rows.forwards(forwards, discounts)
            fixed_rates.update((key, value) for key,value in rates.items() if key[3] == day)
            for (net, currency), buckets in live.items():
                if not buckets:
                    continue
                conversion = rows.conversion(currency, day)
                value = rows.zeros((rows.paths,))
                for first in range(0, len(buckets), rows.width):
                    chunk = buckets[first:first+rows.width]
                    dfs = rows.stack(discounts[(b.key.currency, b.key.discount_curve, b.key.payment_date)]
                                      for b in chunk)
                    constants = rows._constant([b.constant for b in chunk])[:, None]
                    if any(b.rate_slope for b in chunk):
                        zero = rows.zeros((rows.paths,))
                        index_values = rows.stack((fixed_rates[_rate_key(b.key)] if b.key.fixing_date < day
                                      else rates[_rate_key(b.key)]) if b.rate_slope else zero for b in chunk)
                        slopes = rows._constant([b.rate_slope for b in chunk])[:, None]
                        amounts = constants + slopes * index_values
                    else:
                        amounts = constants
                    value = value + rows.sum_rows(amounts * dfs)
                # All path values in one group share the same oriented FX
                # conversion at this exact valuation date. Net across currencies
                # only AFTER applying their local-to-measure conversion.
                result[targets[net], :, row] += value * conversion
    return rows.materialize(result)
