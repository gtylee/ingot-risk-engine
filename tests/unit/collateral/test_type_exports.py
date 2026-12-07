"""The compatibility module must expose the exact implementation objects."""

from ingot.collateral import types
from ingot.collateral import (_validation, closeout_types, gap_types, margin_types,
                              symmetric_types)


def test_public_type_and_private_validator_import_identity():
    for module, names in (
        (margin_types, ("CsaTerms", "MarginEventSchedule", "CollateralStatePaths")),
        (closeout_types, ("CloseoutSchedule", "CollateralizedCloseoutPaths")),
        (gap_types, ("PaidCashflowLedger", "GapCashflowAccumulationFactors", "GapCashflowPaths")),
        (symmetric_types, ("RawSymmetricMporPaths", "DeflatedSymmetricMporPaths")),
        (_validation, ("_ordered_dates", "_matrix", "_validate_identity_currency")),
    ):
        for name in names:
            assert getattr(types, name) is getattr(module, name)
