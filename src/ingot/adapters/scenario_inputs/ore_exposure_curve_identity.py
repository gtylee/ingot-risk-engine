"""Role-qualified curve fingerprints for native-style ORE scenario paths."""
from collections.abc import Callable, Sequence

from ingot.curve_views import curve_fingerprint
from ingot.scenario_pricing.curve_grid_validation import scenario_curve_fingerprint_key


def exposure_curve_fingerprints(discount_refs, forward_refs, discount_curves,
                                forward_curves, view_for: Callable,
                                dates: Sequence, times: Sequence) -> dict[str, str]:
    """Fingerprint each physical curve by role and retain legacy reference keys."""
    result = {}
    by_role = {}
    for role, references, curves in (
        ("discount", discount_refs, discount_curves),
        ("projection", forward_refs, forward_curves),
    ):
        for reference in references:
            fingerprint = curve_fingerprint(view_for(reference, curves[reference]), dates, times)
            result[scenario_curve_fingerprint_key(role, reference)] = fingerprint
            by_role[(role, reference)] = fingerprint
    for reference in set(discount_refs) | set(forward_refs):
        role = "discount" if reference in discount_refs else "projection"
        result[reference] = by_role[(role, reference)]
    return result


__all__ = ["exposure_curve_fingerprints"]
