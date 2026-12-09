"""Source-checked local yield views on one existing LGM currency factor."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import TYPE_CHECKING

import numpy as np

from ingot.curve_views import curve_fingerprint
from ingot.domain.validation import _currency, _date, _text

if TYPE_CHECKING:
    from ingot.scenario_pricing.lgm_market import LgmScenarioMarket, LgmCurveBinding


def yield_role_fingerprint_key(reference: str, currency: str) -> str:
    """Reserved path receipt key for physical curve plus local currency role."""
    return f"native-yield-role:{currency}:{reference}"


def validate_additional_yield_roles(paths, spec, discounts, projections, roles, moving_grid, *,
                                    binding_type):
    """Bind physical curve IDs to the exact paths' currency/source fingerprint."""
    if roles is None:
        return {}
    if not isinstance(roles, Mapping):
        raise TypeError("additional LGM yield roles must be an explicit mapping")
    selected = dict(roles)
    if selected and moving_grid is not None:
        raise ValueError("additional yield roles require direct native LGM curves, not sampled moving grids")
    existing = tuple(discounts.values()) + tuple(projections.values())
    for reference, binding in selected.items():
        _text(reference, "additional yield physical curve ID")
        if (not isinstance(binding, binding_type)
                or reference != binding.reference or binding.currency not in spec.currencies
                or binding.curve.reference_date != paths.identity.clock_reference_date
                or paths.curve_fingerprints.get(reference) != curve_fingerprint(
                    binding.curve, paths.grid.calendar_dates, paths.grid.model_times)
                or paths.curve_fingerprints.get(yield_role_fingerprint_key(
                    reference, binding.currency)) != paths.curve_fingerprints.get(reference)):
            raise ValueError(f"additional LGM yield role differs from the generated paths: {reference!r}")
        if any(old.reference == reference and old.currency != binding.currency for old in existing):
            raise ValueError(f"additional yield role {reference!r} conflicts with existing currency binding")
    return selected


def selected_yield_curve(market: LgmScenarioMarket, currency: str, *, curve_id: str) -> LgmCurveBinding:
    """Resolve an explicitly bound physical local yield role, not a currency guess."""
    code = _currency(currency, "yield role currency")
    reference = _text(curve_id, "yield role physical curve ID")
    if market.conditional_curve_grid is not None:
        raise ValueError("physical yield role queries require direct native LGM curves")
    additional = market.additional_yield_curves.get(reference)
    if additional is not None:
        if additional.currency != code:
            raise ValueError(f"yield role {reference!r} has wrong currency {code}")
        return additional
    matching = [
        binding for binding in (*market.discount_curves.values(), *market.projection_curves.values())
        if binding.reference == reference
    ]
    if not matching or any(binding.currency != code for binding in matching):
        raise ValueError(f"no matching selected LGM yield role {reference!r} for {code}")
    return matching[0]


def local_path_vector(market: LgmScenarioMarket, currency: str, amount,
                      valuation_date: date) -> tuple[str, np.ndarray]:
    """Validate a local scalar or one value per exact path."""
    code = _currency(currency, "local cashflow currency")
    if code not in market.spec.currencies:
        raise ValueError(f"no configured LGM rate factor for {code}")
    market._clock.row(valuation_date)
    if np.ma.isMaskedArray(amount):
        raise ValueError("local path amount cannot be a masked array")
    local = np.asarray(amount, dtype=float)
    if local.ndim == 0:
        local = np.full(len(market.paths.path_ids), float(local))
    if local.shape != (len(market.paths.path_ids),) or not np.isfinite(local).all():
        raise ValueError("known cashflow amount must be a finite path vector")
    return code, local


def local_cashflow_mark(market: LgmScenarioMarket, currency: str, amount,
                        valuation_date: date, payment_date: date, *,
                        curve_id: str | None) -> np.ndarray:
    """Undiscounted reporting conversion is deliberately outside local PV."""
    code, local = local_path_vector(market, currency, amount, valuation_date)
    _date(payment_date, "cashflow payment date")
    # Validate a selected physical role even for an expired payment, rather
    # than letting a mistaken role appear valid when the cashflow is zero.
    binding = selected_yield_curve(market, code, curve_id=curve_id) if curve_id is not None else None
    if payment_date <= valuation_date:
        result = np.zeros(len(market.paths.path_ids), dtype=float)
    else:
        discount = market.conditional_bond(
            code, valuation_date, payment_date, curve=binding.curve if binding is not None else None)
        result = local * discount
    if not np.isfinite(result).all():
        raise ValueError("local conditional cashflow marks must be finite")
    result.setflags(write=False)
    return result


def local_to_reporting(market: LgmScenarioMarket, currency: str, amount,
                       valuation_date: date) -> np.ndarray:
    """Convert a completed local PV to raw reporting money exactly once."""
    code, local = local_path_vector(market, currency, amount, valuation_date)
    if code != market.measure_currency:
        result = local * market.fx_spot(code, market.measure_currency, valuation_date)
    else:
        result = np.array(local, dtype=float, copy=True)
    if not np.isfinite(result).all():
        raise ValueError("raw conditional cashflow marks must be finite")
    result.setflags(write=False)
    return result


def raw_cashflow_mark(market: LgmScenarioMarket, currency: str, amount,
                      valuation_date: date, payment_date: date) -> np.ndarray:
    """Preserve the existing ordinary-market raw cashflow path and addition order."""
    code = currency.upper()
    if code not in market.spec.currencies:
        raise ValueError(f"no configured LGM rate factor for {code}")
    market._clock.row(valuation_date)
    local = np.asarray(amount, dtype=float)
    if local.ndim == 0:
        local = np.full(len(market.paths.path_ids), float(local))
    if local.shape != (len(market.paths.path_ids),) or not np.isfinite(local).all():
        raise ValueError("known cashflow amount must be a finite path vector")
    if payment_date <= valuation_date:
        result = np.zeros(len(market.paths.path_ids), dtype=float)
        result.setflags(write=False)
        return result
    discount = market.conditional_bond(code, valuation_date, payment_date)
    result = local * discount
    if code != market.measure_currency:
        result = result * market.fx_spot(code, market.measure_currency, valuation_date)
    if not np.isfinite(result).all():
        raise ValueError("raw conditional cashflow marks must be finite")
    result.setflags(write=False)
    return result


__all__ = [
    "yield_role_fingerprint_key", "validate_additional_yield_roles", "selected_yield_curve", "local_cashflow_mark", "local_to_reporting", "raw_cashflow_mark",
]
