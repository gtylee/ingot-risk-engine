"""Reconcile source-identical raw factor axes and prove mixed par block closure."""
from __future__ import annotations

from dataclasses import replace
from math import isclose
from typing import Mapping
from xml.etree import ElementTree as ET

import numpy as np

from ingot.adapters.ore_market_selection import resolve_pricing_configuration
from ingot.adapters.risk_inputs.market_risk_combined_types import (
    CombinedParBlockEvidence, CombinedParMatrix, CombinedRiskAxis,
)
from ingot.adapters.risk_inputs.ore_market_risk_rates_fx import MarketRiskRatesFxValuation
from ingot.risk_factors import BuiltNodeKey, RiskFactorKey
from ingot.sensitivity.repricing import RepricingResult
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError


def _same_shift(first: ResolvedShift, second: ResolvedShift, role) -> bool:
    if first == second:
        return True
    # Older credit adapter declares a discount semantic role key. Reconcile
    # exactly to the resolved curve ID from the identical selected raw role,
    # never by matching only a displayed label or comparable numerical output.
    key = first.key
    if key != second.key or key.kind != "DISCOUNT_CURVE":
        return False
    ccy, tenor = key.qualifier, key.coordinate_value("pillar")
    ref = role.objects["DiscountingCurves"].values.get(ccy, "").split("/")
    if len(ref) != 3 or ref[:2] != ["Yield", ccy]:
        return False
    canonical = BuiltNodeKey(f"discount-curve/{ref[2]}/{ccy}/{tenor}")
    semantic = BuiltNodeKey(f"DiscountingCurves/{ccy}/{tenor}")
    if {first.source_key, second.source_key} != {canonical, semantic}:
        return False
    return replace(first, source_key=canonical) == replace(second, source_key=canonical)


def merge_risk_axes(axes: dict[RiskFactorKey, CombinedRiskAxis], *, scope: str, role,
                    repricing: RepricingResult, base_nodes: Mapping[RiskFactorKey, float],
                    reported_shift_overrides: Mapping[RiskFactorKey, float] | None = None,
                    reported_base_overrides: Mapping[RiskFactorKey, float] | None = None) -> None:
    """Merge only verified identical quote identity, shift scheme and base values."""
    shift_overrides = dict(reported_shift_overrides or {})
    base_overrides = dict(reported_base_overrides or {})
    expected = {f.shift.key for f in repricing.factors}
    if expected != set(base_nodes) or (set(shift_overrides) | set(base_overrides)) - expected:
        raise UnsupportedSensitivityError("source lane factor states do not match raw risk axes")
    for factor in repricing.factors:
        key, value = factor.shift.key, base_nodes[factor.shift.key]
        row = CombinedRiskAxis(
            factor.shift, value, factor.actual_shift, base_overrides.get(key, value),
            shift_overrides.get(key, factor.actual_shift), (scope,))
        previous = axes.get(key)
        if previous is None:
            axes[key] = row
            continue
        if (not _same_shift(previous.shift, row.shift, role)
                or any(not isclose(getattr(previous, field), getattr(row, field), abs_tol=5e-12, rel_tol=0)
                       for field in ("base_value", "actual_shift", "reported_base", "reported_shift"))):
            raise UnsupportedSensitivityError(f"incompatible source risk axis shared across scopes: {key}")
        scopes = tuple(dict.fromkeys((*previous.scopes, scope)))
        axes[key] = replace(previous, scopes=scopes)


def assemble_source_par_matrix(rates: MarketRiskRatesFxValuation, credit_par,
                               equity: tuple, axes: Mapping[RiskFactorKey, CombinedRiskAxis]) -> CombinedParMatrix:
    """Combine only disjoint blocks whose source helper dependencies are proved.

    The coupled credit block is already an actual finite-difference matrix
    sharing the rates block. Independently priced equity discount blocks may
    be joined only for selected single-curve rate helpers with no outside
    currency or projection dependency. All other overlaps fail closed.
    """
    rate_matrix = np.asarray(rates.jacobian.values)
    covered_currencies = {k.qualifier for k in rates.jacobian.raw_keys if k.kind == "DISCOUNT_CURVE"}
    if credit_par is None:
        matrix = rate_matrix
        keys = rates.jacobian.raw_keys
        values = dict(rates.par_rates)
        blocks = [CombinedParBlockEvidence("rates", keys, "verified source rate helper closure")]
    else:
        matrix = np.asarray(credit_par.values)
        n = len(rates.jacobian.raw_keys)
        if (tuple(credit_par.raw_keys[:n]) != rates.jacobian.raw_keys
                or tuple(credit_par.par_keys[:n]) != rates.jacobian.par_keys
                or not np.array_equal(matrix[:n, :n], rate_matrix)
                or not np.array_equal(matrix[n:, :n], np.zeros_like(matrix[n:, :n]))
                or any(credit_par.par_rates[k] != rates.par_rates[k] for k in rates.par_rates)):
            raise UnsupportedSensitivityError("coupled credit block does not preserve the verified rate Jacobian")
        if not set(credit_par.credit_discount_dependencies.values()) <= covered_currencies:
            raise UnsupportedSensitivityError("credit par dependencies extend beyond the aligned rate matrix")
        if tuple(credit_par.raw_keys) != tuple(credit_par.par_keys):
            raise UnsupportedSensitivityError("combined rate/credit block requires common axes")
        keys = tuple(credit_par.raw_keys)
        values = dict(credit_par.par_rates)
        blocks = [CombinedParBlockEvidence(
            "coupled_rates_credit", keys,
            "source rate Jacobian preserved; credit helpers use only the selected configured rate discounts")]
    sensitivity = ET.parse(rates.scope.sensitivity_file).getroot()
    for contribution in equity:
        block = contribution.jacobian
        if block is None:
            continue
        if (block.raw_keys == rates.jacobian.raw_keys and block.par_keys == rates.jacobian.par_keys
                and np.allclose(block.values, rate_matrix, rtol=0, atol=5e-12)):
            continue
        if set(block.raw_keys) & set(keys) or block.raw_keys != block.par_keys:
            raise UnsupportedSensitivityError("equity par block overlaps an unverified source dependency")
        currencies = {k.qualifier for k in block.raw_keys if k.kind == "DISCOUNT_CURVE"}
        if (len(currencies) != 1 or any(k.kind != "DISCOUNT_CURVE" for k in block.raw_keys)
                or currencies & covered_currencies):
            raise UnsupportedSensitivityError("equity par block is not an independent discount curve")
        currency, = currencies
        configs = sensitivity.findall(f"./DiscountCurves/DiscountCurve[@ccy='{currency}']/ParConversion")
        if len(configs) != 1:
            raise UnsupportedSensitivityError("equity independent par helper source missing")
        config = configs[0]
        kinds = {kind.strip() for kind in (config.findtext("Instruments") or "").split(",")}
        single = (config.findtext("SingleCurve") or "").casefold() in {"true", "y", "1"}
        if (not single or not kinds <= {"DEP", "IRS", "OIS"}
                or set(n.tag for n in config) - {"Instruments", "SingleCurve", "Conventions"}):
            raise UnsupportedSensitivityError("equity helpers require unverified outside par dependencies")
        size = len(block.raw_keys)
        extended = np.zeros((len(keys) + size, len(keys) + size))
        extended[:len(keys), :len(keys)] = matrix
        extended[len(keys):, len(keys):] = block.values
        matrix = extended
        keys += block.raw_keys
        values.update(contribution.par_rates)
        covered_currencies.add(currency)
        blocks.append(CombinedParBlockEvidence(
            "independent_equity_discount", block.raw_keys,
            "source SingleCurve DEP/IRS/OIS helpers use only their named discount curve"))
    if not set(keys) <= set(axes):
        raise UnsupportedSensitivityError("combined par block has unpublished raw source axes")
    return CombinedParMatrix(
        keys, keys, tuple(tuple(float(v) for v in row) for row in matrix),
        values, tuple(axes[key].shift for key in keys), tuple(blocks))
