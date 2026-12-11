"""Formatting helpers for classic XVA sensitivity reports."""


def report_shift_size(shift, actual_shift: float) -> float:
    """Match ORE's classic XVA detail-report shift-size field.

    Pinned ORE's XvaSensitivityAnalyticImpl::createDetailReport reads this
    field from the scenario-generator shift-size map. That map omits the two
    volatility factor families, so their native report field is zero even
    though the scenario has a nonzero realized move.
    """
    if shift.key.kind in {"SWAPTION_VOLATILITY", "FX_VOLATILITY"}:
        return 0.0
    return actual_shift
