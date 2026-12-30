"""QuantLib Sobol Brownian-bridge normal increments for resolved process grids."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import QuantLib as ql


SOBOL_BRIDGE_QL_STEPS_JOEKUOD7_V1 = "ql-sobol-bridge-steps-joekuo-d7-v1"


@dataclass(frozen=True, slots=True)
class SobolBridgeStream:
    """Path-major QL stream, exposed as (step, factor, path) normals.

    ``factor_order`` is an explicit process order supplied by the caller. It
    must match the bound model's state-process factor order; labels do not
    silently infer coordinates from market currencies or output rows.
    """

    seed: int
    model_times: tuple[float, ...]
    factor_order: tuple[str, ...]
    path_ids: tuple[int, ...]
    process_role: str
    algorithm: str = SOBOL_BRIDGE_QL_STEPS_JOEKUOD7_V1
    full_factor_order: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.algorithm != SOBOL_BRIDGE_QL_STEPS_JOEKUOD7_V1:
            raise ValueError("unsupported Sobol bridge algorithm")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("Sobol seed must be an unsigned 32-bit integer")
        times = tuple(self.model_times)
        if len(times) < 2 or times[0] != 0 or any(
            not isinstance(t, (int, float)) or isinstance(t, bool) or not np.isfinite(t)
            for t in times
        ) or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("Sobol process grid must strictly increase from zero")
        factors = tuple(self.factor_order)
        if not factors or any(not isinstance(f, str) or not f.strip() for f in factors) or len(set(factors)) != len(factors):
            raise ValueError("factor order must contain unique named process factors")
        full = factors if self.full_factor_order is None else tuple(self.full_factor_order)
        if (full[:len(factors)] != factors or len(set(full)) != len(full)
                or any(not isinstance(x, str) or not x.strip() for x in full)):
            raise ValueError("full Sobol factor order must have the retained model as its prefix")
        object.__setattr__(self, "full_factor_order", full)
        paths = tuple(self.path_ids)
        if not paths or paths != tuple(range(len(paths))):
            raise ValueError("path IDs must be contiguous source sample indices from zero")
        if self.process_role not in {"domestic_cross_asset", "lgm"}:
            raise ValueError("process role must distinguish domestic cross-asset and LGM streams")
        object.__setattr__(self, "model_times", tuple(float(t) for t in times))
        object.__setattr__(self, "factor_order", factors)
        object.__setattr__(self, "path_ids", paths)


    def cursor(self) -> SobolBridgeCursor:
        """Create an independent forward-only cursor over this source sequence."""
        return SobolBridgeCursor(self)

    def draws(self, path_start: int = 0, path_count: int | None = None) -> np.ndarray:
        """Replay QL paths from seed and return a read-only requested slice."""
        # Random access remains stateless: a new cursor owns each replay.
        if path_start is None:
            raise ValueError("requested Sobol path chunk is outside the stream")
        return self.cursor().draws(path_start, path_count)


class SobolBridgeCursor:
    """One bounded forward pass through the global source sample IDs.

    Chunking changes only transport, not the full Sobol dimension or the
    Brownian bridge. Each cursor is independent and intentionally cannot
    rewind; use stream.draws() for arbitrary windows. No past draw slab is
    retained. This object is not shared between concurrent workers.
    """

    __slots__ = ("_stream", "_generator", "_bridge", "_next_path")

    def __init__(self, stream: SobolBridgeStream) -> None:
        self._stream = stream
        self._generator = None
        self._bridge = None
        self._next_path = 0

    @property
    def next_path(self) -> int:
        """The next unconsumed global source sample ID (count at exhaustion)."""
        return self._next_path

    def draws(self, path_start: int | None = None, path_count: int | None = None) -> np.ndarray:
        """Consume the next slice, optionally skipping forward to a global ID."""
        total = len(self._stream.path_ids)
        if path_start is None:
            path_start = self._next_path
        if isinstance(path_start, bool) or not isinstance(path_start, int):
            raise ValueError("requested Sobol path chunk is outside the stream")
        if path_count is None:
            path_count = total - path_start
        if (isinstance(path_count, bool) or not isinstance(path_count, int) or
                path_start < 0 or path_count <= 0 or path_start + path_count > total):
            raise ValueError("requested Sobol path chunk is outside the stream")
        if path_start < self._next_path:
            raise ValueError("Sobol cursor cannot rewind to an already consumed path")

        steps = len(self._stream.model_times) - 1
        factors = len(self._stream.full_factor_order)
        retained = len(self._stream.factor_order)
        if self._generator is None:
            # Same native operations as SobolBrownianGenerator:
            # SobolRsg + InverseCumulativeNormal and Steps ordering. QL's
            # bridge uses the number of steps, not model times. Even when
            # retaining a prefix, construct the full source dimension.
            self._generator = ql.InvCumulativeSobolGaussianRsg(
                ql.SobolRsg(factors * steps, self._stream.seed, ql.SobolRsg.JoeKuoD7),
                ql.InverseCumulativeNormal(),
            )
            self._bridge = ql.BrownianBridge(steps)
        result = np.empty((steps, retained, path_count), dtype=np.float64)
        for path in range(self._next_path, path_start + path_count):
            sample = self._generator.nextSequence()
            self._next_path = path + 1
            if path < path_start:
                # Source index was consumed; the bridge is stateless.
                continue
            sequence = sample.value()
            for factor in range(retained):
                result[:, factor, path - path_start] = self._bridge.transform(
                    sequence[factor::factors])
        result.setflags(write=False)
        return result
