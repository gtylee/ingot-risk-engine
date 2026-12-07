"""Bind an ORE FX node to its selected direct or inverse raw spot quote."""
from __future__ import annotations

from ingot.sensitivity.fx_spot import FxSpotNodeBinding, FxSpotOrientation
from ingot.sensitivity.types import ResolvedShift, UnsupportedSensitivityError
from ingot.adapters.risk_inputs.ore_stress import ResolvedStressShift


def selected_fx_spot_binding(shift: ResolvedShift | ResolvedStressShift,
                             snapshot, base_currency: str) -> FxSpotNodeBinding:
    """Require the registered source to match the active ORE FX market mapping."""
    node_pair = tuple(shift.key.qualifier.split("/"))
    try:
        binding = (shift.fx_spot_binding if isinstance(shift, ResolvedShift)
                   else FxSpotNodeBinding.from_source_quote(node_pair, shift.source_key))
    except ValueError as exc:
        raise UnsupportedSensitivityError("FX source mapping is missing or malformed") from exc
    if isinstance(shift, ResolvedStressShift) and binding.orientation is FxSpotOrientation.INVERSE:
        raise UnsupportedSensitivityError("inverse FX stress needs its own node-space transformation")

    inverse_pair = node_pair[::-1]
    direct_ref = snapshot.fx_spot_references.get(node_pair)
    inverse_ref = snapshot.fx_spot_references.get(inverse_pair)
    # ORE FXTriangulation resolves a configured direct quote first, then uses
    # the reciprocal reverse quote when the direct pair is absent.
    if direct_ref is not None:
        selected_pair, selected_ref = node_pair, direct_ref
    elif inverse_ref is not None:
        selected_pair, selected_ref = inverse_pair, inverse_ref
    else:
        raise UnsupportedSensitivityError("selected ORE FX node has no direct or inverse source mapping")

    expected_ref = f"FX/{binding.source_pair[0]}/{binding.source_pair[1]}"
    qid = binding.source_key.value
    if (shift.source_role != "FxSpots" or shift.currency != base_currency
            or snapshot.base_currency != base_currency
            or shift.representation != "spot" or shift.unit != "quote_per_base"
            or shift.domain != "fx" or binding.node_pair != node_pair
            or binding.source_key != shift.source_key
            or selected_pair != binding.source_pair or selected_ref != expected_ref
            or snapshot.fx_spots.get(binding.source_pair) != snapshot.quote_values.get(qid)
            or snapshot.quote_values.get(qid, 0.0) <= 0):
        raise UnsupportedSensitivityError(
            "raw FX shift does not match the selected direct or inverse ORE spot source")
    return binding
