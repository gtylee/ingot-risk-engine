"""ORE-format netting exposure report for the source Symmetric MPOR route."""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from ingot.adapters.scenario_inputs.ore_mpor_predecessor import OreMporPredecessorRun
from ingot.adapters.scenario_inputs.ore_mpor_xva import OreMporPredecessorXva
from ingot.errors import UnsupportedInputError
from ingot.reports.exposure import render_netting_exposure, rows_from_deflated_profile


def render_ore_mpor_netting_report(run: OreMporPredecessorRun,
                                   result: OreMporPredecessorXva) -> str:
    """Publish source-bound EPE/ENE/PFE, settled VM and Basel exposure rows.

    The ordinary pricing-role discount curve converts deflated EPE/ENE to
    Basel EE; no scenario-path numeraire is applied a second time.
    """
    run.assert_sources_unchanged()
    if result.exposure.identity != run.generated.scenarios.identity:
        raise UnsupportedInputError("MPOR report source scenario identity differs")
    profile = result.exposure.profiles
    role = run.source.market_roles["pricing"]
    mapping = role.objects.get("DiscountingCurves")
    reference = mapping.values.get(result.currency) if mapping is not None else None
    discount = run.pricing_market.discount_curves[result.currency]
    if reference != discount.reference:
        raise UnsupportedInputError("MPOR Basel report requires selected ordinary pricing discount curve")
    factors = tuple(discount.curve.discount_at_date(day) for day in profile.dates)
    rows, _ = rows_from_deflated_profile(
        profile, discount_factors=factors, discount_reference=reference,
        contract_maturity=result.exposure.maturity, key=result.netting_set_id,
        netting=True, expected_collateral=result.exposure.expected_collateral,
    )
    # Native exposure cubes retain EPE and ENE in float storage; Basel and PFE
    # are independently accumulated doubles, not resampled from those values.
    rows = tuple(replace(row, values=dict(row.values,
                         EPE=float(np.float32(profile.epe[i])),
                         ENE=float(np.float32(profile.ene[i]))))
                 for i, row in enumerate(rows))
    return render_netting_exposure(profile.dates[0], profile.dates[-1], result.currency, rows)
