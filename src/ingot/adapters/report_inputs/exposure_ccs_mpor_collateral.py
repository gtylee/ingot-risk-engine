"""Bind scenario CSA fixing coordinates to the paired or replay margin ledger."""
from __future__ import annotations

import numpy as np
import QuantLib as ql

from ingot.adapters.ore_exposure_fixings import load_exposure_fixings
from ingot.adapters.scenario_inputs.ore_mpor_remuneration import _next_fixing, _pydate
from ingot.collateral.remuneration import CollateralFxPaths, PathwiseFixingLedger
from ingot.conventions.indices import make_overnight_index
from ingot.errors import UnsupportedInputError
from ingot.market.fx import fx_spot_conversion_factor


def bind_ccs_mpor_collateral_inputs(assembly, cube, scenarios, terms, scenario_sha256):
    """Use the rate bound at each default date/path, never forecast future rates."""
    name = terms.remuneration_index
    role = assembly.roles["simulation"]
    reference = role.selector.objects["IndexForwardingCurves"].values.get(name)
    index_curve = assembly.available_curves.get(reference)
    if index_curve is None or not reference or (0, name) not in scenarios.keys:
        raise UnsupportedInputError("CCS MPOR collateral requires its selected remuneration curve and scenario fixing")
    try:
        index = make_overnight_index(name, forwarding_curve=index_curve)
    except (KeyError, ValueError) as exc:
        raise UnsupportedInputError("CCS MPOR collateral requires a supported overnight index") from exc
    asof = ql.Date.from_date(cube.dates[0])
    if index.currency().code() != terms.currency or not index.isValidFixingDate(asof):
        raise UnsupportedInputError("CCS MPOR collateral needs matching currency and a valid as-of fixing date")
    fixing_dates = [_next_fixing(index, date) for date in cube.dates]
    values = [index.valueDate(day) for day in fixing_dates]
    maturities = [index.maturityDate(day) for day in values]
    counter = index.dayCounter()
    accruals = tuple(counter.yearFraction(a, b) for a, b in zip(values, maturities, strict=True))
    history = load_exposure_fixings(assembly)
    today = history.get((name.upper(), cube.dates[0]))
    if today is None:
        today = (index_curve.discount(values[0]) / index_curve.discount(maturities[0]) - 1.0) / accruals[0]
    rates = scenarios.values[:, :, scenarios.keys.index((0, name))]
    fx = None
    if terms.currency != cube.currency:
        key = (1, terms.currency)
        if key not in scenarios.keys:
            raise UnsupportedInputError("CCS MPOR collateral requires its native scenario FX coordinate")
        try:
            today_fx = fx_spot_conversion_factor(
                {(pair[:3], pair[3:]): value for pair, value in role.fx_spots.items()},
                terms.currency, cube.currency,
            )
            path_fx = scenarios.values[:, :, scenarios.keys.index(key)]
            fx = CollateralFxPaths(terms.currency, cube.dates,
                ((today_fx,) * len(cube.path_ids), *map(tuple, path_fx)), cube.identity)
        except ValueError as exc:
            raise UnsupportedInputError("CCS MPOR collateral requires positive, bound reporting-currency FX") from exc
    ledger = PathwiseFixingLedger(
        name, terms.currency, counter.name(), reference, cube.dates,
        tuple(map(_pydate, fixing_dates)), tuple(map(_pydate, values)),
        tuple(map(_pydate, maturities)), accruals,
        ((today,) * len(cube.path_ids), *map(tuple, rates)),
        cube.path_ids, cube.identity, scenario_sha256, fx,
    )
    # The native aggregation coordinates contain future numeraires only.
    numeraires = scenarios.values[:, :, scenarios.keys.index((2, ""))].T
    return ledger, np.column_stack((np.ones(len(cube.path_ids)), numeraires))
