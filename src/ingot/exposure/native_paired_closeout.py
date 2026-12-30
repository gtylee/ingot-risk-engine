"""Internal raw closeout marks after the ORE float32 storage boundary."""
from dataclasses import dataclass
from datetime import date

from ingot.exposure.array_storage import NativeStoredFloat32Array
from ingot.scenario_identity import ScenarioIdentity, canonical_day_counter


@dataclass(frozen=True, slots=True)
class NativeRawCloseoutCube:
    """Raw, not deflated, native-rounded closeouts labelled by default dates.

    Only the paired native transport uses this compact owner. The published
    economic TradeMarkCube continues to require float64 raw marks.
    """

    trade_ids: tuple[str, ...]
    dates: tuple[date, ...]
    marks: NativeStoredFloat32Array
    currency: str
    clock_id: str
    path_ids: tuple[int | str, ...]
    identity: ScenarioIdentity

    def __post_init__(self):
        ids, dates, paths = tuple(self.trade_ids), tuple(self.dates), tuple(self.path_ids)
        if (not ids or any(not item for item in ids) or len(ids) != len(set(ids))
                or not dates or dates[0] != self.identity.clock_reference_date
                or any(right <= left for left, right in zip(dates, dates[1:]))
                or paths != self.identity.path_ids
                or self.currency.upper() != self.identity.base_currency
                or canonical_day_counter(self.clock_id) != self.identity.day_counter
                or not isinstance(self.marks, NativeStoredFloat32Array)
                or self.marks.shape != (len(ids), len(paths), len(dates))):
            raise ValueError("native raw closeout requires aligned source trade/date/path identities")
        object.__setattr__(self, "trade_ids", ids)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "currency", self.currency.upper())
        object.__setattr__(self, "clock_id", canonical_day_counter(self.clock_id))
