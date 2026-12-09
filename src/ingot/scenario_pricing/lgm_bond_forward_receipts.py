"""Immutable source-bound forward payoff and frozen receivable evidence."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ingot.domain.validation import _currency, _date, _finite, _text
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_swap_paths import LgmSwapPathMarks


def _fingerprint(value: str, label: str) -> str:
    value = _text(value, label)
    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{label} must be a SHA-256 fingerprint")
    return value


def _vector_bytes(value, *, shape, label, positive=False) -> bytes:
    if np.ma.isMaskedArray(value):
        raise ValueError(f"{label} requires complete path values")
    vector = np.asarray(value, dtype="<f8")
    if (vector.shape != shape or not np.isfinite(vector).all()
            or positive and np.any(vector <= 0.)):
        raise ValueError(f"{label} requires finite {'positive ' if positive else ''}values on the exact path axis")
    return vector.tobytes()


@dataclass(frozen=True, slots=True, init=False)
class ForwardRealisedPayoff:
    """Local payoff fixed at F and the exact discount vectors used until S.

    Same-day physical settlement records a net economic transfer, not a
    contractual cash payment. Delayed native cash freezes the local amount
    at F and re-discounts it until S. It is explicitly not an ORE parity
    claim. The emitted receipt digest binds the plan, source curve role,
    exact path identity, realised amounts, discount vectors and compensation.
    """

    trade_id: str
    currency: str
    fixing_date: date
    payment_date: date
    identity: ScenarioIdentity
    settlement_type: str
    frozen_cash_receivable: bool
    compensation_date: date | None
    compensation_amount: float
    payoff_discount_curve_id: str
    payoff_discount_curve_fingerprint: str
    frozen_discount_dates: tuple[date, ...]
    plan_fingerprint: str
    _amount_bytes: bytes = field(repr=False)
    _discount_bytes: bytes = field(repr=False)

    def __init__(
        self, *, trade_id, currency, fixing_date, payment_date, identity,
        signed_local_amount, settlement_type, frozen_cash_receivable,
        payoff_discount_curve_id, payoff_discount_curve_fingerprint,
        frozen_discount_dates, frozen_discount_factors, plan_fingerprint,
        compensation_date=None, compensation_amount=0.,
    ):
        _date(fixing_date, "forward payoff fixing date")
        _date(payment_date, "forward payoff payment date")
        if (not isinstance(identity, ScenarioIdentity) or identity.measure != "LGM"
                or not identity.clock_reference_date < fixing_date <= payment_date
                or settlement_type not in {"Cash", "Physical"}
                or type(frozen_cash_receivable) is not bool
                or frozen_cash_receivable != (payment_date > fixing_date)
                or frozen_cash_receivable and settlement_type != "Cash"):
            raise ValueError("forward payoff receipt has inconsistent identity, dates or settlement")
        _finite(compensation_amount, "signed forward compensation")
        if compensation_date is not None:
            _date(compensation_date, "forward compensation date")
            if not identity.clock_reference_date < compensation_date <= fixing_date:
                raise ValueError("forward compensation must be a live separate payment no later than F")
        if (compensation_date is None) != (compensation_amount == 0.):
            raise ValueError("forward compensation amount and date must be supplied together")
        dates = tuple(frozen_discount_dates)
        if (any(type(day) is not date or not fixing_date <= day < payment_date for day in dates)
                or any(a >= b for a, b in zip(dates, dates[1:]))
                or bool(dates) != frozen_cash_receivable
                or dates and dates[0] != fixing_date):
            raise ValueError("frozen payoff discount dates must start at F and strictly precede S")
        count = len(identity.path_ids)
        amount_bytes = _vector_bytes(signed_local_amount, shape=(count,), label="forward payoff")
        discount_bytes = _vector_bytes(
            frozen_discount_factors, shape=(len(dates), count), positive=True, label="frozen payoff discounts")
        for name, value in (
            ("trade_id", _text(trade_id, "forward trade ID")),
            ("currency", _currency(currency, "forward payoff currency")),
            ("fixing_date", fixing_date), ("payment_date", payment_date), ("identity", identity),
            ("settlement_type", settlement_type), ("frozen_cash_receivable", frozen_cash_receivable),
            ("compensation_date", compensation_date), ("compensation_amount", compensation_amount),
            ("payoff_discount_curve_id", _text(payoff_discount_curve_id, "forward payoff discount curve ID")),
            ("payoff_discount_curve_fingerprint",
             _fingerprint(payoff_discount_curve_fingerprint, "forward payoff discount curve fingerprint")),
            ("frozen_discount_dates", dates),
            ("plan_fingerprint", _fingerprint(plan_fingerprint, "compiled forward plan fingerprint")),
            ("_amount_bytes", amount_bytes), ("_discount_bytes", discount_bytes),
        ):
            object.__setattr__(self, name, value)

    @property
    def signed_local_amount(self) -> np.ndarray:
        return np.frombuffer(self._amount_bytes, dtype="<f8")

    @property
    def frozen_discount_factors(self) -> np.ndarray:
        return np.frombuffer(self._discount_bytes, dtype="<f8").reshape(
            (len(self.frozen_discount_dates), len(self.identity.path_ids)))

    @property
    def receipt_digest(self) -> str:
        """Standalone digest of actual emitted evidence, not a claim of parity."""
        metadata = (self.trade_id, self.currency, self.fixing_date, self.payment_date,
                    self.identity, self.settlement_type, self.frozen_cash_receivable,
                    self.compensation_date, self.compensation_amount,
                    self.payoff_discount_curve_id, self.payoff_discount_curve_fingerprint,
                    self.frozen_discount_dates, self.plan_fingerprint)
        digest = sha256(repr(metadata).encode("utf-8"))
        digest.update(self._amount_bytes)
        digest.update(self._discount_bytes)
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class LgmBondForwardPathMarks(LgmSwapPathMarks):
    payoff_receipts: Mapping[str, ForwardRealisedPayoff]
    payoff_receipt_digests: Mapping[str, str]

    def __post_init__(self):
        LgmSwapPathMarks.__post_init__(self)
        receipts, digests = dict(self.payoff_receipts), dict(self.payoff_receipt_digests)
        if set(receipts) != set(self.marks) or set(digests) != set(receipts):
            raise ValueError("forward receipt IDs and digests must match the marked trades")
        for trade, receipt in receipts.items():
            if (not isinstance(receipt, ForwardRealisedPayoff)
                    or receipt.trade_id != trade or receipt.identity != self.identity
                    or receipt.fixing_date not in self.dates or receipt.payment_date not in self.dates
                    or receipt.compensation_date is not None and receipt.compensation_date not in self.dates
                    or receipt.frozen_discount_dates != tuple(
                        day for day in self.dates if receipt.fixing_date <= day < receipt.payment_date)):
                raise ValueError("forward payoff receipts must bind exact dates and path axes")
            if digests[trade] != receipt.receipt_digest:
                raise ValueError("forward payoff receipt differs from independently emitted digest")
        object.__setattr__(self, "payoff_receipts", MappingProxyType(receipts))
        object.__setattr__(self, "payoff_receipt_digests", MappingProxyType(digests))


__all__ = ["ForwardRealisedPayoff", "LgmBondForwardPathMarks"]
