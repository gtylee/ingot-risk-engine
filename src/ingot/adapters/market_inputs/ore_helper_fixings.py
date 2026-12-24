"""Request-scoped QuantLib fixing history for source calibration helpers."""
from __future__ import annotations

from types import SimpleNamespace

from ingot.domain.fixings import FixingSelection
from ingot.market_builders.helper_fixings import (
    index_history, selected_curve_history, selected_index_fixings,
    selected_index_history,
)


def fixing_policy_request(selection: FixingSelection | None, *, curve_config_file,
                          conventions_file, fixing_data_file=None, **extra):
    if selection is not None and not selection.source_is_unchanged():
        raise ValueError("fixing source changed after request binding")
    return SimpleNamespace(
        curve_config_file=curve_config_file, conventions_file=conventions_file,
        fixing_data_file=(fixing_data_file if fixing_data_file is not None else
                          selection.source_path if selection is not None else None),
        context=SimpleNamespace(asof=selection.asof) if selection is not None else None,
        imply_todays_fixings=(selection.imply_todays_fixings if selection is not None else None),
        fixing_cutoff=(selection.cutoff if selection is not None else None),
        fixing_selection=selection, **extra)


__all__ = [
    "fixing_policy_request", "index_history", "selected_curve_history",
    "selected_index_fixings", "selected_index_history",
]
