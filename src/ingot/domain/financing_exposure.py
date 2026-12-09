"""Explicit legal/source attribution and retained-security lot checks for financing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from ingot.domain.validation import _text
from ingot.exposure.native import CounterpartyMarkAssignment, counterparties_by_netting
from ingot.products.bond_forward_terms import BondForwardContract
from ingot.products.bond_repo_terms import BondRepoContract


FORWARD_CASH_PAYOFF = "forward_cash_payoff"
REPO_CASH_ONLY = "repo_cash_only_unsecured"
REPO_CASH_SECURITY = "repo_cash_plus_security_ore_termination"


@dataclass(frozen=True, slots=True, kw_only=True)
class FinancingExposureAttribution:
    """Explicit counterparty, netting agreement and selected financing mark basis.

    No security identifier or issuer determines a financing counterparty.
    ORE termination is a model convention, not a verified GMRA legal closeout.
    A repo including the security leg must identify its retained security lot.
    """

    trade_id: str
    counterparty: str
    netting_set: str
    agreement_id: str
    provenance: str
    closeout_basis: str
    security_position_id: str | None = None
    allow_frozen_cash_receivable: bool = False

    def __post_init__(self):
        for name in ("trade_id", "counterparty", "netting_set", "agreement_id",
                     "provenance", "closeout_basis"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        if self.security_position_id is not None:
            object.__setattr__(self, "security_position_id",
                               _text(self.security_position_id, "retained security position ID"))
        if self.closeout_basis not in {FORWARD_CASH_PAYOFF, REPO_CASH_ONLY, REPO_CASH_SECURITY}:
            raise ValueError("unsupported financing closeout basis")
        if (self.security_position_id is not None) != (self.closeout_basis == REPO_CASH_SECURITY):
            raise ValueError("only included-security repo requires an explicit retained security position ID")
        if type(self.allow_frozen_cash_receivable) is not bool:
            raise TypeError("frozen cash receivable permission must be explicit boolean")
        if self.allow_frozen_cash_receivable and self.closeout_basis != FORWARD_CASH_PAYOFF:
            raise ValueError("frozen cash receivable applies only to the forward cash payoff")

    @property
    def assignment(self) -> CounterpartyMarkAssignment:
        return CounterpartyMarkAssignment(trade_id=self.trade_id,
            counterparty=self.counterparty, netting_set=self.netting_set)


@dataclass(frozen=True, slots=True, kw_only=True)
class CrossProductNettingAttestation:
    """Caller attestation of an actual shared net, not an inferred CSA or GMRA."""

    netting_set: str
    counterparty: str
    financing_agreement_ids: tuple[str, ...]
    provenance: str

    def __post_init__(self):
        for name in ("netting_set", "counterparty", "provenance"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        agreements = tuple(_text(value, "financing agreement ID")
                           for value in self.financing_agreement_ids)
        if not agreements or len(agreements) != len(set(agreements)):
            raise ValueError("netting attestation needs unique explicit financing agreement IDs")
        object.__setattr__(self, "financing_agreement_ids", tuple(sorted(agreements)))


def validate_financing_attributions(*, financing_trades, attributions):
    """One receipt per outer financing trade, checked against its actual mark basis."""
    entries = tuple(attributions)
    if (any(not isinstance(row, FinancingExposureAttribution) for row in entries)
            or len(entries) != len({row.trade_id for row in entries})
            or {row.trade_id for row in entries} != {trade.trade_id for trade in financing_trades}):
        raise ValueError("exactly one explicit financing attribution per outer trade is required")
    rows = {row.trade_id: row for row in entries}
    for trade in financing_trades:
        row = rows[trade.trade_id]
        if isinstance(trade, BondForwardContract):
            if row.closeout_basis != FORWARD_CASH_PAYOFF:
                raise ValueError("bond forward must declare forward_cash_payoff basis")
        elif isinstance(trade, BondRepoContract):
            basis = REPO_CASH_SECURITY if trade.include_security_leg else REPO_CASH_ONLY
            if row.closeout_basis != basis:
                raise ValueError("repo closeout basis must match include_security_leg exactly")
        else:
            raise TypeError("unsupported financing attribution product")
    return tuple(rows[trade.trade_id] for trade in financing_trades)


def validate_retained_security_lots(*, bond_attributions, financing_attributions):
    """Prevent double counting an explicitly owned security lot, not an issue ID.

    Requiring all top-level holdings' lots when any repo includes its security
    prevents an unlabeled holding from bypassing the overlap check.
    """
    included = tuple(row for row in financing_attributions
                     if row.closeout_basis == REPO_CASH_SECURITY)
    if included and any(row.security_position_id is None for row in bond_attributions):
        raise ValueError("retained-security repo requires explicit lot IDs on all cash-bond holdings")
    positions = tuple(row.security_position_id for row in (*bond_attributions, *included)
                      if row.security_position_id is not None)
    if len(positions) != len(set(positions)):
        raise ValueError("duplicate retained security position ID across holdings or repos")


def validate_financing_netting_attestations(*, derivative_assignments, financing_attributions,
                                            attestations):
    entries = tuple(attestations)
    if (any(not isinstance(row, CrossProductNettingAttestation) for row in entries)
            or len(entries) != len({row.netting_set for row in entries})):
        raise ValueError("unique typed cross-product netting attestations required")
    financing_assignments = tuple(row.assignment for row in financing_attributions)
    counterparties = counterparties_by_netting(tuple(derivative_assignments) + financing_assignments)
    derivative_nets = {row.netting_set for row in derivative_assignments}
    by_net = {}
    agreement_owners = {}
    for row in financing_attributions:
        by_net.setdefault(row.netting_set, []).append(row)
        if agreement_owners.setdefault(row.agreement_id, row.counterparty) != row.counterparty:
            raise ValueError("a financing agreement ID cannot identify different counterparties")
    required = {}
    for net, rows in by_net.items():
        agreements = tuple(sorted({row.agreement_id for row in rows}))
        # Cross-contract/mark-basis mixes are explicit, not inferred from the
        # mere fact that the caller supplied identical netting-set strings.
        if net in derivative_nets or len(agreements) > 1 or len({r.closeout_basis for r in rows}) > 1:
            required[net] = (counterparties[net], agreements)
    supplied = {row.netting_set: (row.counterparty, row.financing_agreement_ids) for row in entries}
    if supplied != required:
        raise ValueError("cross-product netting attestation must exactly cover shared nets, counterparties and financing agreements")
    return tuple(sorted(entries, key=lambda row: row.netting_set))
