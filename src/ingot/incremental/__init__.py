"""Opt-in typed incremental native analytics; ordinary run() is unchanged."""
from .audit import ExecutionReceipt, StageCount, StageExecution
from .session import (
    IncrementalFallback, IncrementalOutcome, IncrementalSession,
    StageAdapter, StaleGenerationError,
)
from .native_adapter import NativeIncrementalAdapter
from .types import (
    ChangeSet, CreditChange, CurveChange, DiscountNodeChange, FixingChange,
    IncrementalSnapshot, KeyDiff, QuoteChange, RequestReplacement,
    SemanticDiff, SpotChange, TradeChange,
)

__all__ = [
    "IncrementalSession", "IncrementalSnapshot", "IncrementalOutcome",
    "ChangeSet", "TradeChange", "CurveChange", "QuoteChange",
    "DiscountNodeChange", "FixingChange", "SpotChange", "CreditChange",
    "RequestReplacement", "KeyDiff", "SemanticDiff", "ExecutionReceipt",
    "StageCount", "StageExecution", "StageAdapter", "IncrementalFallback",
    "StaleGenerationError", "NativeIncrementalAdapter",
]
