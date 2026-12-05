"""Immutable result shape for the bounded USD cap/floor path diagnostic."""
from dataclasses import dataclass
from datetime import date
import numpy as np
from ingot.scenario_identity import ScenarioIdentity
from ingot.exposure import TradeMarkCube

@dataclass(frozen=True, slots=True)
class CapFloorPathValues:
    """Ex-dividend USD marks and optionlet payment ledger in [date,path] order."""
    dates: tuple[date, ...]
    values: np.ndarray
    paid_cashflows: np.ndarray
    identity: ScenarioIdentity
    trade_id: str
    volatility_convention: str
    source_surface: str
    source_sha256: tuple[tuple[str,str], ...]
    discount_curve_provenance: str
    projection_curve_provenance: str
    scope: str = "USD single-rate path pricing diagnostic; not original EUR multicurrency XVA"

    def __post_init__(self):
        dates = tuple(self.dates)
        shape = (len(dates), len(self.identity.path_ids))
        if (not dates or dates[0] != self.identity.clock_reference_date
                or not self.trade_id or self.identity.base_currency != "USD"
                or not self.volatility_convention or not self.source_surface
                or not self.discount_curve_provenance or not self.projection_curve_provenance
                or "diagnostic" not in self.scope):
            raise ValueError("USD cap/floor marks require identity, trade and volatility provenance")
        values = np.array(self.values, dtype=float, copy=True)
        paid = np.array(self.paid_cashflows, dtype=float, copy=True)
        if (values.shape != shape or paid.shape != shape or not np.isfinite(values).all()
                or not np.isfinite(paid).all()):
            raise ValueError("cap/floor values and paid cashflows must be finite [date,path]")
        values.setflags(write=False); paid.setflags(write=False)
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "paid_cashflows", paid)
        hashes=tuple((str(name),str(digest)) for name,digest in self.source_sha256)
        if (not hashes or len({name for name,_ in hashes}) != len(hashes)
                or any(len(digest) != 64 for _,digest in hashes)):
            raise ValueError("cap/floor source SHA-256 provenance is required")
        object.__setattr__(self,"source_sha256",hashes)

def capfloor_to_trade_mark_cube(result: CapFloorPathValues) -> TradeMarkCube:
    """Adapt USD path values into canonical raw exposure-cube order."""
    return TradeMarkCube((result.trade_id,), result.dates,
        (tuple(map(tuple, result.values.T)),), result.identity.base_currency,
        result.identity.day_counter,
        result.identity.path_ids, result.identity)
