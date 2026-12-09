"""Source-bound incremental generation and typed semantic updates.

The normalized source is the same typed native request accepted by the cold
engine. It contains data, never calibrated QL handles or hidden global state.
No change list is taken as proof of invalidation: the actual old/new source
is compared after applying the transaction.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import date
from math import isfinite
from typing import Generic, Mapping, TypeAlias, TypeVar

from ingot.conventions.runtime import quantlib_runtime_identity
from ingot.domain.analytics_request import AnalyticsRequest, Portfolio
from ingot.domain.native_analytics import NativeCreditConfiguration
from ingot.market.fx_spot import FxSpotQuote
from ingot.market.native_inputs import DatedCurve
from ingot.market.native_recipe_types import NativeCurveRecipe
from ingot.native_cross_currency import CrossCurrencyLgmRequest

from .audit import require_digest, require_name, source_identity

IncrementalRequest: TypeAlias = AnalyticsRequest | CrossCurrencyLgmRequest


@dataclass(frozen=True, slots=True)
class IncrementalSnapshot:
    """A single immutable, normalized native source at one committed generation."""
    request: IncrementalRequest
    generation: int = 0
    source_digest: str = field(init=False)
    runtime_identity: str = field(init=False)

    def __post_init__(self):
        if type(self.request) not in (AnalyticsRequest, CrossCurrencyLgmRequest):
            raise TypeError("incremental session requires a typed native analytics or cross-currency LGM request")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("generation must be a nonnegative integer")
        object.__setattr__(self, "source_digest", source_identity(self.request))
        object.__setattr__(self, "runtime_identity", quantlib_runtime_identity())


@dataclass(frozen=True, slots=True)
class TradeChange:
    """Upsert a typed trade at existing ID/order, append new ID, or remove."""
    trade_id: str
    trade: object | None

    def __post_init__(self):
        require_name(self.trade_id, "trade ID")
        if self.trade is not None:
            Portfolio((self.trade,))
            if self.trade.trade_id != self.trade_id:
                raise ValueError("trade change ID differs from supplied trade")


@dataclass(frozen=True, slots=True)
class CurveChange:
    """Replace/add a full physical dated curve or raw quote recipe, or remove."""
    curve_id: str
    curve: DatedCurve | NativeCurveRecipe | None

    def __post_init__(self):
        require_name(self.curve_id, "curve ID")
        if self.curve is not None and (
                type(self.curve) not in (DatedCurve, NativeCurveRecipe)
                or self.curve.curve_id != self.curve_id):
            raise ValueError("curve change requires matching typed curve ID")


@dataclass(frozen=True, slots=True)
class QuoteChange:
    """Absolute new decimal-rate value of an existing named raw helper quote."""
    curve_id: str
    quote_id: str
    rate: float

    def __post_init__(self):
        require_name(self.curve_id, "curve ID")
        require_name(self.quote_id, "quote ID")
        object.__setattr__(self, "rate", _finite_number(self.rate, "quote rate"))


@dataclass(frozen=True, slots=True)
class DiscountNodeChange:
    """Absolute new discount factor (not yield) on an existing physical node."""
    curve_id: str
    node_date: date
    discount: float

    def __post_init__(self):
        require_name(self.curve_id, "curve ID")
        if type(self.node_date) is not date:
            raise ValueError("curve node requires a calendar date")
        value = _finite_number(self.discount, "discount factor")
        if value <= 0:
            raise ValueError("discount factor must be positive")
        object.__setattr__(self, "discount", value)


@dataclass(frozen=True, slots=True)
class FixingChange:
    """Upsert or remove a historical fixing in decimal units."""
    index: str
    fixing_date: date
    rate: float | None

    def __post_init__(self):
        require_name(self.index, "fixing index")
        object.__setattr__(self, "index", self.index.upper())
        if type(self.fixing_date) is not date:
            raise ValueError("fixing requires a calendar date")
        if self.rate is not None:
            object.__setattr__(self, "rate", _finite_number(self.rate, "fixing rate"))


@dataclass(frozen=True, slots=True)
class SpotChange:
    """Replace existing explicitly ordered FX spot; never assume inverse pair."""
    spot: FxSpotQuote

    def __post_init__(self):
        if type(self.spot) is not FxSpotQuote:
            raise TypeError("spot change requires a typed oriented spot")


@dataclass(frozen=True, slots=True)
class CreditChange:
    """Replace the explicitly selected whole static credit configuration."""
    credit: NativeCreditConfiguration | None

    def __post_init__(self):
        if self.credit is not None and type(self.credit) is not NativeCreditConfiguration:
            raise TypeError("credit change requires typed static credit")


@dataclass(frozen=True, slots=True)
class RequestReplacement:
    """Replace the complete typed source atomically (e.g. model, grid or as-of)."""
    request: IncrementalRequest

    def __post_init__(self):
        if type(self.request) not in (AnalyticsRequest, CrossCurrencyLgmRequest):
            raise TypeError("replacement requires a supported typed native request")


SourceChange: TypeAlias = (
    TradeChange | CurveChange | QuoteChange | DiscountNodeChange | FixingChange
    | SpotChange | CreditChange | RequestReplacement)
_CHANGE_TYPES = (TradeChange, CurveChange, QuoteChange, DiscountNodeChange,
                 FixingChange, SpotChange, CreditChange, RequestReplacement)


@dataclass(frozen=True, slots=True)
class ChangeSet:
    """Compare-and-swap update of an exact parent generation."""
    expected_generation: int
    updates: tuple[SourceChange, ...] = ()

    def __post_init__(self):
        if type(self.expected_generation) is not int or self.expected_generation < 0:
            raise ValueError("expected_generation must be a nonnegative integer")
        updates = tuple(self.updates)
        if any(type(item) not in _CHANGE_TYPES for item in updates):
            raise TypeError("changes require typed source updates")
        if any(isinstance(item, RequestReplacement) for item in updates) and len(updates) != 1:
            raise ValueError("whole-source replacement cannot be mixed with patches")
        keys = tuple(_change_key(item) for item in updates)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate source change identity")
        replaced = {item.curve_id for item in updates if isinstance(item, CurveChange)}
        if any(isinstance(item, (QuoteChange, DiscountNodeChange))
               and item.curve_id in replaced for item in updates):
            raise ValueError("full curve replacement conflicts with node/quote change")
        object.__setattr__(self, "updates", updates)


def _finite_number(value, label):
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _change_key(item):
    if isinstance(item, TradeChange):
        return "trade", item.trade_id
    if isinstance(item, CurveChange):
        return "curve", item.curve_id
    if isinstance(item, QuoteChange):
        return "quote", item.curve_id, item.quote_id
    if isinstance(item, DiscountNodeChange):
        return "discount", item.curve_id, item.node_date
    if isinstance(item, FixingChange):
        return "fixing", item.index, item.fixing_date
    if isinstance(item, SpotChange):
        return "spot", item.spot.base_currency, item.spot.quote_currency
    if isinstance(item, CreditChange):
        return "credit",
    return "request",


Key = TypeVar("Key")


@dataclass(frozen=True, slots=True)
class KeyDiff(Generic[Key]):
    added: tuple[Key, ...] = ()
    removed: tuple[Key, ...] = ()
    modified: tuple[Key, ...] = ()
    order_changed: bool = False

    def __post_init__(self):
        all_keys = []
        for name in ("added", "removed", "modified"):
            values = tuple(getattr(self, name))
            object.__setattr__(self, name, values)
            all_keys.extend(values)
        if len(set(all_keys)) != len(all_keys) or type(self.order_changed) is not bool:
            raise ValueError("diff coordinates must be distinct; explicit order flag required")

    @property
    def changed(self):
        return bool(self.added or self.removed or self.modified or self.order_changed)


def _key_diff(before: Mapping[Key, object], after: Mapping[Key, object], *,
              ordered: bool = False) -> KeyDiff[Key]:
    return KeyDiff(
        tuple(key for key in after if key not in before),
        tuple(key for key in before if key not in after),
        tuple(key for key in after if key in before
              and source_identity(before[key]) != source_identity(after[key])),
        ordered and tuple(key for key in before if key in after) !=
        tuple(key for key in after if key in before))


@dataclass(frozen=True, slots=True)
class SemanticDiff:
    """Actual changed source coordinates; not a cache-invalidation certificate."""
    before_digest: str | None
    after_digest: str
    sections: tuple[str, ...]
    trades: KeyDiff[str]
    curves: KeyDiff[str]
    quotes: KeyDiff[tuple[str, str]]
    discount_nodes: KeyDiff[tuple[str, date]]
    fixings: KeyDiff[tuple[str, date]]
    spots: KeyDiff[tuple[str, str]]
    credit_nets: KeyDiff[str]
    market_metadata_changed: bool

    def __post_init__(self):
        require_digest(self.after_digest, "changed source")
        if self.before_digest is not None:
            require_digest(self.before_digest, "previous source")
        sections = tuple(self.sections)
        for name in sections:
            require_name(name, "changed section")
        if len(set(sections)) != len(sections):
            raise ValueError("changed sections must be unique")
        object.__setattr__(self, "sections", sections)
        keys = (self.trades, self.curves, self.quotes, self.discount_nodes,
                self.fixings, self.spots, self.credit_nets)
        if (any(type(diff) is not KeyDiff for diff in keys)
                or type(self.market_metadata_changed) is not bool
                or (self.is_noop and (sections or any(diff.changed for diff in keys)
                                      or self.market_metadata_changed))):
            raise ValueError("semantic source diff is inconsistent")

    @property
    def is_noop(self) -> bool:
        return self.before_digest == self.after_digest

    @classmethod
    def between(cls, before: IncrementalSnapshot | None,
                after: IncrementalSnapshot) -> SemanticDiff:
        old = before.request if before is not None else None
        new = after.request
        if old is not None and type(old) is not type(new):
            raise TypeError("session request type cannot change")
        if before is not None and before.source_digest == after.source_digest:
            return cls(before.source_digest, after.source_digest, (),
                       KeyDiff(), KeyDiff(), KeyDiff(), KeyDiff(), KeyDiff(),
                       KeyDiff(), KeyDiff(), False)
        sections = tuple(row.name for row in fields(new)
                         if old is None or source_identity(getattr(old, row.name)) !=
                         source_identity(getattr(new, row.name)))
        return cls(before.source_digest if before else None, after.source_digest, sections,
                   _key_diff(_trades(old), _trades(new), ordered=True),
                   _key_diff(_curves(old), _curves(new), ordered=True),
                   _key_diff(_quotes(old), _quotes(new), ordered=True),
                   _key_diff(_discounts(old), _discounts(new), ordered=True),
                   _key_diff(_fixings(old), _fixings(new)),
                   _key_diff(_spots(old), _spots(new), ordered=True),
                   _key_diff(_credit_nets(old), _credit_nets(new), ordered=True),
                   source_identity(_market_metadata(old)) != source_identity(_market_metadata(new)))


def _trades(request):
    return {} if request is None else {row.trade_id: row for row in request.portfolio.trades}


def _curves(request):
    return {} if request is None else {row.curve_id: row for row in request.market.curves}


def _quotes(request):
    return {(curve.curve_id, row.quote_id): row for curve in _curves(request).values()
            if isinstance(curve, NativeCurveRecipe) for row in curve.quotes}


def _discounts(request):
    return {(curve.curve_id, day): value for curve in _curves(request).values()
            if isinstance(curve, DatedCurve) for day, value in curve.knots}


def _fixings(request):
    return {} if request is None else request.market.fixings


def _spots(request):
    return {(row.base_currency, row.quote_currency): row
            for row in getattr(request, "spots", ())}


def _credit_nets(request):
    credit = getattr(request, "credit", None)
    return {} if credit is None else {row.netting_set: row for row in credit.netting_sets}


def _market_metadata(request):
    if request is None:
        return None
    return tuple((row.name, getattr(request.market, row.name))
                 for row in fields(request.market) if row.name not in {"curves", "fixings"})
