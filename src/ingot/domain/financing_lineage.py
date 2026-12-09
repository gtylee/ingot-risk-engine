"""Immutable financing mark receipts and exact shared-grid checks."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

import numpy as np

from ingot.domain.financing_exposure import (
    FORWARD_CASH_PAYOFF, REPO_CASH_ONLY, REPO_CASH_SECURITY, FinancingExposureAttribution,
)
from ingot.domain.validation import _currency, _date, _text
from ingot.exposure.array_storage import Float64Array
from ingot.scenario_identity import ScenarioIdentity
from ingot.scenario_pricing.lgm_yield_roles import yield_role_fingerprint_key


@dataclass(frozen=True, slots=True, kw_only=True)
class RepoMarkReceipt:
    """Actual signed local cash/security components of the selected repo mark.

    The ORE included-security termination representation is not evidence of
    an enforceable GMRA closeout. Cash-only is deliberately labelled
    unsecured financing and never includes a security holding.
    """

    trade_id: str
    currency: str
    repayment_date: date
    identity: ScenarioIdentity
    dates: tuple[date, ...]
    mark_basis: str
    cash_local_marks: Float64Array
    security_local_marks: Float64Array

    def __post_init__(self):
        object.__setattr__(self, "trade_id", _text(self.trade_id, "repo trade ID"))
        object.__setattr__(self, "currency", _currency(self.currency, "repo currency"))
        _date(self.repayment_date, "repo repayment date")
        dates = tuple(self.dates)
        if (not isinstance(self.identity, ScenarioIdentity) or not dates
                or dates[0] != self.identity.clock_reference_date
                or self.repayment_date not in dates
                or any(a >= b for a, b in zip(dates, dates[1:]))):
            raise ValueError("repo receipt must bind its exact event-grid dates")
        object.__setattr__(self, "dates", dates)
        if self.mark_basis not in {"cash_only", "ore_include_security_leg"}:
            raise ValueError("unknown actual repo mark basis")
        shape = len(dates), len(self.identity.path_ids)
        for name in ("cash_local_marks", "security_local_marks"):
            marks = Float64Array.from_values(getattr(self, name), shape, name=name)
            if np.any(marks.array[dates.index(self.repayment_date):] != 0.):
                raise ValueError("repo remaining marks must vanish from repayment date")
            object.__setattr__(self, name, marks)
        if self.mark_basis == "cash_only" and np.any(self.security_local_marks.array != 0.):
            raise ValueError("cash-only unsecured repo cannot retain a security mark")


def validate_financing_mark_receipts(*, paths, financing_marks, attributions,
                                     forward_receipts, forward_receipt_digests, repo_receipts):
    """Check outer obligations, exact settlement events and once-converted repo marks."""
    attrs = tuple(attributions)
    if (any(not isinstance(row, FinancingExposureAttribution) for row in attrs)
            or len(attrs) != len({row.trade_id for row in attrs})):
        raise ValueError("typed unique financing attributions required")
    forward, repo = dict(forward_receipts), dict(repo_receipts)
    digests = dict(forward_receipt_digests)
    ids = tuple(row.trade_id for row in attrs)
    if bool(ids) != (financing_marks is not None):
        raise ValueError("financing marks must bind exactly the attributed outer obligations")
    if financing_marks is not None and (financing_marks.trade_ids != ids
            or financing_marks.identity != paths.identity
            or financing_marks.dates != paths.grid.calendar_dates):
        raise ValueError("financing marks must bind the outer trades and shared scenario")
    forward_ids = {row.trade_id for row in attrs if row.closeout_basis == FORWARD_CASH_PAYOFF}
    repo_ids = set(ids) - forward_ids
    if set(forward) != forward_ids or set(digests) != forward_ids or set(repo) != repo_ids:
        raise ValueError("financing payoff/component receipts must exactly cover their mark bases")
    if not attrs:
        return MappingProxyType(forward), MappingProxyType(digests), MappingProxyType(repo)
    dates = paths.grid.calendar_dates
    indices = {key: i for i, key in enumerate(ids)}
    base = paths.base_currency
    for row in attrs:
        marks = financing_marks.marks.array[indices[row.trade_id]].T
        if row.closeout_basis == FORWARD_CASH_PAYOFF:
            from ingot.scenario_pricing.lgm_bond_forward_paths import ForwardRealisedPayoff
            receipt = forward[row.trade_id]
            if (not isinstance(receipt, ForwardRealisedPayoff)
                    or receipt.trade_id != row.trade_id or receipt.identity != paths.identity
                    or receipt.currency not in paths.rate_states
                    or receipt.fixing_date not in dates or receipt.payment_date not in dates
                    or receipt.payment_date < receipt.fixing_date
                    or (receipt.payment_date > receipt.fixing_date and not row.allow_frozen_cash_receivable)):
                raise ValueError("forward payoff receipt must bind the selected fixing/settlement and shared paths")
            fixing, payment = dates.index(receipt.fixing_date), dates.index(receipt.payment_date)
            if np.any(marks[payment:] != 0.):
                raise ValueError("forward remaining marks must vanish from payoff payment date")
            role_key = yield_role_fingerprint_key(receipt.payoff_discount_curve_id, receipt.currency)
            if (paths.curve_fingerprints.get(role_key) != receipt.payoff_discount_curve_fingerprint
                    or paths.curve_fingerprints.get(receipt.payoff_discount_curve_id)
                    != receipt.payoff_discount_curve_fingerprint):
                raise ValueError("forward payoff discount receipt differs from the selected local curve role")
            if receipt.frozen_discount_dates != dates[fixing:payment]:
                raise ValueError("forward frozen discount receipt must cover all exact unpaid dates")
            if fixing < payment:
                # No compensation lies after F, so the raw marks now consist
                # solely of the realized local payoff, conditional DF and FX.
                local = receipt.signed_local_amount[None, :] * receipt.frozen_discount_factors
                expected = (local if receipt.currency == base else
                            local * paths.fx_spots[receipt.currency + base][fixing:payment])
                if not np.array_equal(marks[fixing:payment], expected):
                    raise ValueError("forward frozen payoff differs from the actual raw marks and conditional discount/FX")
            if digests[row.trade_id] != receipt.receipt_digest:
                # Immediate ex-payment marks are zero and cannot independently
                # identify a realized amount. Retain the emitted plan-bound
                # digest separately rather than derive a payoff from zero.
                raise ValueError("forward payoff receipt digest differs from the actual emitted plan receipt")
        else:
            receipt = repo[row.trade_id]
            basis = "cash_only" if row.closeout_basis == REPO_CASH_ONLY else "ore_include_security_leg"
            if (not isinstance(receipt, RepoMarkReceipt) or receipt.trade_id != row.trade_id
                    or receipt.identity != paths.identity or receipt.dates != dates
                    or receipt.currency not in paths.rate_states or receipt.mark_basis != basis):
                raise ValueError("repo component receipt must bind the selected mark basis and shared paths")
            local = receipt.cash_local_marks.array + receipt.security_local_marks.array
            expected = local if receipt.currency == base else local * paths.fx_spots[receipt.currency + base]
            if not np.array_equal(marks, expected):
                raise ValueError("repo outer mark differs from its signed components and once-applied FX")
    return MappingProxyType(forward), MappingProxyType(digests), MappingProxyType(repo)
