"""Exact contiguous slices of a fully generated source scenario population."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ingot.simulation.paths import ScenarioPaths


@dataclass(frozen=True, slots=True)
class ParentBoundPathSlice:
    """A child path population with explicit, validated parent lineage.

    A slice retains the full run's model/source fingerprint because it is a
    selection of that generated population, not a new simulation. Its exact
    child path IDs remain distinct in ScenarioIdentity, so normal joins
    cannot confuse a slice with the complete source run.
    """
    parent: ScenarioPaths
    start: int
    stop: int
    paths: ScenarioPaths

    def __post_init__(self) -> None:
        parent, child = self.parent, self.paths
        if (type(self.start) is not int or type(self.stop) is not int
                or not 0 <= self.start < self.stop <= len(parent.path_ids)):
            raise ValueError("path slice must be a nonempty contiguous parent range")
        ids = parent.path_ids[self.start:self.stop]
        if (child.path_ids != ids or child.identity != replace(parent.identity, path_ids=ids)
                or child.grid != parent.grid or child.grid_fingerprint != parent.grid_fingerprint
                or child.model_spec_fingerprint != parent.model_spec_fingerprint
                or child.index_convention_identity != parent.index_convention_identity
                or dict(child.model_fingerprints) != dict(parent.model_fingerprints)
                or dict(child.curve_fingerprints) != dict(parent.curve_fingerprints)):
            raise ValueError("path slice does not retain its exact parent run and path IDs")
        for name in ("rate_states", "fx_spots", "numeraires"):
            parent_values, child_values = getattr(parent, name), getattr(child, name)
            if (tuple(parent_values) != tuple(child_values)
                    or any(not np.array_equal(child_values[key], values[:, self.start:self.stop])
                           for key, values in parent_values.items())):
                raise ValueError("path slice values differ from their source parent")

    @classmethod
    def from_parent(cls, parent: ScenarioPaths, start: int, stop: int) -> ParentBoundPathSlice:
        if (not isinstance(parent, ScenarioPaths) or type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= len(parent.path_ids)):
            raise ValueError("path slice must be a nonempty contiguous parent range")
        ids = parent.path_ids[start:stop]
        def sliced(mapping):
            return {key: arr[:, start:stop] for key, arr in mapping.items()}
        child = replace(parent, path_ids=ids, identity=replace(parent.identity, path_ids=ids),
            rate_states=sliced(parent.rate_states), fx_spots=sliced(parent.fx_spots),
            numeraires=sliced(parent.numeraires))
        return cls(parent, start, stop, child)
