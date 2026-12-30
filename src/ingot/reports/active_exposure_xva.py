"""Scoped netting exposure and CVA diagnostics for active collateral ledgers."""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

from ingot.exposure.ore_credit import ore_exposure_storage
from ingot.reports.exposure import rows_from_deflated_profile, render_netting_exposure
from ingot.reports.xva import XVA_FIELDS, XvaRow, render_xva


def render_active_csa_diagnostic_reports(
    *, profiles_by_netting_set, adjustments_by_netting_set, netting_maturities,
    expected_collateral_by_active_netting, discount_factors, discount_reference,
    currency,
) -> Mapping[str, str]:
    """Render calculated netting results without fabricating allocation or side XVA.

    The active collateral rows are supplied by the source-bound ledger;
    inactive agreements retain the ordinary uncollateralised exposure
    profile. Diagnostic filenames deliberately do not imply a complete
    native XVA report for the active-CSA book.
    """
    nets = set(profiles_by_netting_set)
    if (not expected_collateral_by_active_netting
            or not set(expected_collateral_by_active_netting) <= nets
            or set(adjustments_by_netting_set) != nets or set(netting_maturities) != nets):
        raise ValueError("active CSA diagnostic requires matching source netting results")
    reports = {}
    xva = []
    for net, profile in profiles_by_netting_set.items():
        expected = expected_collateral_by_active_netting.get(net)
        if expected is None:
            expected = (profile.epe[0] - profile.ene[0], *((0.0,) * (len(profile.dates) - 1)))
        if profile.currency != currency or len(expected) != len(profile.dates):
            raise ValueError("active CSA diagnostic profile currency or date axis differs")
        rows, basel = rows_from_deflated_profile(
            profile, discount_factors=discount_factors, discount_reference=discount_reference,
            contract_maturity=netting_maturities[net], key=net, netting=True, expected_collateral=expected,
        )
        # ORE exposes float32-stored EPE/ENE, while PFE and Basel
        # quantities stay independently accumulated doubles.
        published = ore_exposure_storage(profile)
        rows = tuple(replace(row, values=dict(row.values, EPE=published.epe[i], ENE=published.ene[i]))
                     for i, row in enumerate(rows))
        reports[f"exposure_nettingset_{net}_diagnostic.csv"] = render_netting_exposure(
            profile.dates[0], profile.dates[-1], profile.currency, rows)
        fields = {key: None for key in XVA_FIELDS}
        fields.update(CVA=adjustments_by_netting_set[net].cva, BaselEPE=basel[0], BaselEEPE=basel[1])
        xva.append(XvaRow(None, net, profile.currency, "None", fields))
    reports["xva_diagnostic.csv"] = render_xva(currency, xva)
    return reports
