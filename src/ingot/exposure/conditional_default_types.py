"""Immutable source contracts and results for named-default conditional stress."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from math import fsum, isfinite, isclose
from types import MappingProxyType
from typing import Mapping

from ingot.collateral import (
    CollateralizedCloseoutPaths, CsaTerms, GapCashflowAccumulationFactors,
    MarginEventSchedule, PaidCashflowLedger, PathwiseFixingLedger,
)
from ingot.domain.validation import _text
from ingot.exposure.kernels import NumerairePaths, TradeMarkCube
from ingot.exposure.native import CounterpartyMarkAssignment, counterparties_by_netting
from ingot.market_graph.cache import stable_digest
from ingot.scenario_identity import ScenarioIdentity


@dataclass(frozen=True, slots=True, kw_only=True)
class ConditionalMarketReceipt:
    """Exact supplied mark/numeraire fingerprint, not proof of a default law."""

    shock_id: str
    source_provenance: str
    pre_default_provenance: str | None
    external_repricing_digest: str | None
    identity: ScenarioIdentity
    dates: tuple[date, ...]
    trade_ids: tuple[str, ...]
    repriced_marks_fingerprint: str
    pre_default_marks_fingerprint: str | None
    numeraire_fingerprint: str
    source_digest: str
    mark_basis: str = "raw_reporting_currency_ex_payment"


@dataclass(frozen=True, slots=True, kw_only=True)
class ConditionalStressMarket:
    """One explicitly aligned scenario source for a named default event.

    All marks are signed, ex-payment remaining PVs in reporting currency.
    The caller independently reprices them after its stated shock; the
    receipt binds supplied values and declared source, not a source oracle.
    Pre-default marks, when supplied, are unshocked and use the same identity
    and exact axes (not merely the same number of paths). Numeraire paths
    must be consistent with the supplied conditional scenario.
    """

    shock_id: str
    source_provenance: str
    repriced_marks: TradeMarkCube = field(repr=False)
    numeraires: NumerairePaths = field(repr=False)
    pre_default_marks: TradeMarkCube | None = field(default=None, repr=False)
    pre_default_provenance: str | None = None
    external_repricing_digest: str | None = None
    receipt: ConditionalMarketReceipt = field(init=False)

    def __post_init__(self):
        for label in ("shock_id", "source_provenance"):
            object.__setattr__(self, label, _text(getattr(self, label), label))
        raw, prior, nums = self.repriced_marks, self.pre_default_marks, self.numeraires
        if type(raw) is not TradeMarkCube or (prior is not None and type(prior) is not TradeMarkCube):
            raise TypeError("conditional stress requires raw TradeMarkCube marks, not deflated marks")
        if type(nums) is not NumerairePaths:
            raise TypeError("conditional stress requires exact typed NumerairePaths")
        if (raw.identity != nums.identity or raw.dates != nums.dates
                or raw.path_ids != nums.path_ids or raw.clock_id != nums.clock_id
                or raw.currency != raw.identity.measure_currency):
            raise ValueError("stress marks and numeraire must share exact scenario/time/path and measure currency")
        if prior is not None:
            if (prior.identity != raw.identity or prior.dates != raw.dates
                    or prior.trade_ids != raw.trade_ids or prior.path_ids != raw.path_ids
                    or prior.currency != raw.currency or prior.clock_id != raw.clock_id):
                raise ValueError("unshocked pre-default marks must share exact stress scenario, trade and date axes")
            object.__setattr__(self, "pre_default_provenance",
                               _text(self.pre_default_provenance, "unshocked mark provenance"))
        elif self.pre_default_provenance is not None:
            raise ValueError("pre-default provenance requires an actual unshocked mark cube")
        digest = self.external_repricing_digest
        if digest is not None and (type(digest) is not str or len(digest) != 64
                                   or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("external repricing receipt must be an explicit SHA256 digest")
        raw_fp = raw.marks.payload_fingerprint
        prior_fp = prior.marks.payload_fingerprint if prior is not None else None
        num_fp = nums.values.payload_fingerprint
        identity = raw.identity
        source_digest = stable_digest((
            "conditional-default-raw-market-v1", self.shock_id, self.source_provenance,
            self.pre_default_provenance, digest, identity, raw.dates, raw.trade_ids,
            raw.currency, raw.clock_id, raw_fp, prior_fp, num_fp,
        ))
        object.__setattr__(self, "receipt", ConditionalMarketReceipt(
            shock_id=self.shock_id, source_provenance=self.source_provenance,
            pre_default_provenance=self.pre_default_provenance,
            external_repricing_digest=digest, identity=identity,
            dates=raw.dates, trade_ids=raw.trade_ids,
            repriced_marks_fingerprint=raw_fp, pre_default_marks_fingerprint=prior_fp,
            numeraire_fingerprint=num_fp, source_digest=source_digest,
        ))


@dataclass(frozen=True, slots=True, kw_only=True)
class ConditionalPathWeights:
    """Normalized masses *within* the hypothetical named-default scenario."""

    identity: ScenarioIdentity
    path_ids: tuple[int | str, ...]
    weights: tuple[float, ...]
    provenance: str

    def __post_init__(self):
        paths, raw = tuple(self.path_ids), tuple(self.weights)
        if (type(self.identity) is not ScenarioIdentity or paths != self.identity.path_ids
                or len(raw) != len(paths) or any(isinstance(x, bool) for x in raw)):
            raise ValueError("conditional weights must match the exact scenario path order")
        values = tuple(float(x) for x in raw)
        if (any(not isfinite(x) or x < 0 or x > 1 for x in values)
                or not isclose(fsum(values), 1.0, rel_tol=0., abs_tol=1e-12)):
            raise ValueError("conditional path weights must be finite, nonnegative and sum to one")
        object.__setattr__(self, "path_ids", paths)
        object.__setattr__(self, "weights", values)
        object.__setattr__(self, "provenance", _text(self.provenance, "conditional weight provenance"))


@dataclass(frozen=True, slots=True, kw_only=True)
class ConditionalDefaultNettingTerms:
    """Explicit inactive CSA or bounded active same-currency cash VM.

    An immediate closeout has no gap by definition. Any positive MPOR
    requires an explicit paid cashflow ledger and accumulation policy, even
    when the ledger is empty. No payments are inferred from missing inputs.
    """

    netting_set: str
    provenance: str
    csa_terms: CsaTerms | None = None
    margin_schedule: MarginEventSchedule | None = None
    initial_vm: float = 0.
    remuneration_fixings: PathwiseFixingLedger | None = None
    paid_cashflows: PaidCashflowLedger | None = None
    gap_accumulation: GapCashflowAccumulationFactors | None = None

    def __post_init__(self):
        for name in ("netting_set", "provenance"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        if isinstance(self.initial_vm, bool) or not isfinite(float(self.initial_vm)):
            raise ValueError("initial VM must be a finite signed scalar")
        object.__setattr__(self, "initial_vm", float(self.initial_vm))
        if self.csa_terms is None:
            if (self.margin_schedule is not None or self.initial_vm != 0.
                    or self.remuneration_fixings is not None):
                raise ValueError("inactive CSA cannot have margin calls, initial VM or remuneration fixings")
        elif (type(self.csa_terms) is not CsaTerms
              or type(self.margin_schedule) is not MarginEventSchedule):
            raise TypeError("active CSA requires exact typed CsaTerms and MarginEventSchedule")
        if self.remuneration_fixings is not None and type(self.remuneration_fixings) is not PathwiseFixingLedger:
            raise TypeError("remuneration requires typed PathwiseFixingLedger")
        if ((self.paid_cashflows is None) != (self.gap_accumulation is None)
                or (self.paid_cashflows is not None and (
                    type(self.paid_cashflows) is not PaidCashflowLedger
                    or type(self.gap_accumulation) is not GapCashflowAccumulationFactors))):
            raise TypeError("gap requires both typed PaidCashflowLedger and accumulation factors")


@dataclass(frozen=True, slots=True, kw_only=True)
class NamedDefaultStressRequest:
    """Single conditional named default; no marginal probability or hazard inputs."""

    counterparty: str
    default_date: date
    closeout_date: date
    market: ConditionalStressMarket = field(repr=False)
    assignments: tuple[CounterpartyMarkAssignment, ...]
    netting_terms: tuple[ConditionalDefaultNettingTerms, ...]
    lgd: float
    path_weights: ConditionalPathWeights | None = None

    def __post_init__(self):
        cp = _text(self.counterparty, "named counterparty")
        object.__setattr__(self, "counterparty", cp)
        if type(self.market) is not ConditionalStressMarket:
            raise TypeError("typed independently repriced ConditionalStressMarket is required")
        raw = self.market.repriced_marks
        if (type(self.default_date) is not date or type(self.closeout_date) is not date
                or self.default_date > self.closeout_date
                or self.default_date not in raw.dates or self.closeout_date not in raw.dates):
            raise ValueError("exact default and closeout dates must be ordered dates on the market grid")
        if (isinstance(self.lgd, bool) or not isfinite(float(self.lgd))
                or not 0. <= float(self.lgd) <= 1.):
            raise ValueError("LGD must lie in [0,1]")
        object.__setattr__(self, "lgd", float(self.lgd))
        assignments = tuple(self.assignments)
        counterparties = counterparties_by_netting(assignments)
        if tuple(row.trade_id for row in assignments) != raw.trade_ids:
            raise ValueError("complete counterparty assignments must match exact raw trade order")
        selected = tuple(net for net, owner in counterparties.items() if owner == cp)
        if not selected:
            raise ValueError("named counterparty has no assigned legal netting sets")
        terms = tuple(self.netting_terms)
        if any(type(item) is not ConditionalDefaultNettingTerms for item in terms):
            raise TypeError("typed conditional netting terms required")
        by_net = {row.netting_set: row for row in terms}
        if len(by_net) != len(terms) or set(by_net) != set(selected):
            raise ValueError("explicit netting terms must cover exactly the named counterparty's legal sets")
        for net in selected:
            self._validate_netting_source(by_net[net], raw)
        weights = self.path_weights
        if weights is None:
            weights = ConditionalPathWeights(
                identity=raw.identity, path_ids=raw.path_ids,
                weights=(1. / len(raw.path_ids),) * len(raw.path_ids),
                provenance="equal conditional scenario path weights",
            )
        if type(weights) is not ConditionalPathWeights or weights.identity != raw.identity:
            raise ValueError("conditional path weights must match the exact stressed scenario identity")
        object.__setattr__(self, "assignments", assignments)
        object.__setattr__(self, "netting_terms", tuple(by_net[net] for net in selected))
        object.__setattr__(self, "path_weights", weights)

    def _validate_netting_source(self, row, raw):
        if row.csa_terms is not None:
            if row.csa_terms.currency != raw.currency or row.margin_schedule.dates != raw.dates:
                raise ValueError("active CSA currency and margin dates must match the exact raw market grid")
            if (any(day < self.default_date for day in row.margin_schedule.call_dates)
                    and self.market.pre_default_marks is None):
                raise ValueError("pre-default margin calls require explicit unshocked mark paths")
        if row.remuneration_fixings is not None and (
                row.remuneration_fixings.identity != raw.identity
                or row.remuneration_fixings.path_ids != raw.path_ids
                or row.remuneration_fixings.currency != raw.currency):
            raise ValueError("remuneration ledger must share exact scenario, currency and paths")
        ledger = row.paid_cashflows
        if ledger is None:
            if self.closeout_date > self.default_date:
                raise ValueError("positive MPOR requires explicit gap payment ledger and accumulation")
        elif (ledger.netting_set != row.netting_set or ledger.identity != raw.identity
              or ledger.currency != raw.currency or ledger.path_ids != raw.path_ids
              or any(self.default_date < day <= self.closeout_date and day not in raw.dates
                     for day in ledger.payment_dates)):
            raise ValueError("gap ledger must match named legal net, scenario and exact gap-payment dates")


@dataclass(frozen=True, slots=True, kw_only=True)
class ConditionalNettingDefaultLoss:
    """Signed raw closeout and once-deflated conditional loss, for one legal net."""

    trade_ids: tuple[str, ...]
    collateral_mode: str
    netting_provenance: str
    raw_closeout: CollateralizedCloseoutPaths
    deflated_signed_closeout: tuple[float, ...]
    loss_at_closeout: tuple[float, ...]
    deflated_loss: tuple[float, ...]
    conditional_expected_loss_at_closeout: float
    conditional_expected_deflated_loss: float

    def __post_init__(self):
        trade_ids = tuple(self.trade_ids)
        if not trade_ids or len(set(trade_ids)) != len(trade_ids):
            raise ValueError("conditional loss requires unique constituent trade IDs")
        if (type(self.raw_closeout) is not CollateralizedCloseoutPaths
                or len(self.raw_closeout.default_dates) != 1):
            raise ValueError("conditional net loss requires one exact raw closeout event")
        if self.collateral_mode not in ("active_cash_vm", "inactive_csa"):
            raise ValueError("explicit supported collateral mode required")
        object.__setattr__(self, "trade_ids", trade_ids)
        object.__setattr__(self, "netting_provenance",
                           _text(self.netting_provenance, "netting provenance"))
        for label in ("deflated_signed_closeout", "loss_at_closeout", "deflated_loss"):
            values = tuple(float(x) for x in getattr(self, label))
            if (len(values) != len(self.raw_closeout.identity.path_ids)
                    or any(not isfinite(x) or (label != "deflated_signed_closeout" and x < 0)
                           for x in values)):
                raise ValueError("conditional net loss vectors must match finite path axis and sign")
            object.__setattr__(self, label, values)


@dataclass(frozen=True, slots=True, kw_only=True)
class NamedDefaultStressResult:
    """Hypothetical conditional stress loss, not a pricing CVA or DVA."""

    counterparty: str
    default_date: date
    closeout_date: date
    lgd: float
    path_weights: ConditionalPathWeights
    market_receipt: ConditionalMarketReceipt
    closeout_numeraires: tuple[float, ...]
    source_digest: str
    by_netting_set: Mapping[str, ConditionalNettingDefaultLoss]
    loss_at_closeout: tuple[float, ...]
    deflated_loss: tuple[float, ...]
    conditional_expected_loss_at_closeout: float
    conditional_expected_deflated_loss: float
    result_basis: str = "named_default_conditional_stress_not_cva"

    def __post_init__(self):
        receipt, weights = self.market_receipt, self.path_weights
        if (type(receipt) is not ConditionalMarketReceipt
                or type(weights) is not ConditionalPathWeights
                or weights.identity != receipt.identity
                or self.default_date not in receipt.dates
                or self.closeout_date not in receipt.dates
                or self.default_date > self.closeout_date
                or not 0 <= self.lgd <= 1
                or self.result_basis != "named_default_conditional_stress_not_cva"):
            raise ValueError("conditional result source, date, weight or LGD mismatch")
        numeraires = tuple(float(x) for x in self.closeout_numeraires)
        if (len(numeraires) != len(weights.path_ids)
                or any(not isfinite(x) or x <= 0 for x in numeraires)):
            raise ValueError("positive exact closeout numeraire vector required")
        by_net = dict(self.by_netting_set)
        if not by_net:
            raise ValueError("conditional result requires named legal net loss")
        selected_trades = set()
        for net, item in by_net.items():
            if type(item) is not ConditionalNettingDefaultLoss:
                raise TypeError("typed conditional net loss required")
            closeout = item.raw_closeout
            if (closeout.netting_set != net or closeout.identity != receipt.identity
                    or closeout.default_dates != (self.default_date,)
                    or closeout.closeout_dates != (self.closeout_date,)
                    or not set(item.trade_ids).issubset(receipt.trade_ids)
                    or selected_trades.intersection(item.trade_ids)):
                raise ValueError("conditional result legal net source and axes mismatch")
            selected_trades.update(item.trade_ids)
            signed = closeout.raw_exposure[0]
            deflated = tuple(x/n for x, n in zip(signed, numeraires, strict=True))
            loss = tuple(self.lgd*max(x, 0.) for x in signed)
            disco = tuple(self.lgd*max(x, 0.) for x in deflated)
            if (item.deflated_signed_closeout != deflated or item.loss_at_closeout != loss
                    or item.deflated_loss != disco
                    or item.conditional_expected_loss_at_closeout != _conditional_mean(loss, weights.weights)
                    or item.conditional_expected_deflated_loss != _conditional_mean(disco, weights.weights)):
                raise ValueError("conditional net loss disagrees with closeout, LGD or weights")
        for label, expected_label in (
                ("loss_at_closeout", "conditional_expected_loss_at_closeout"),
                ("deflated_loss", "conditional_expected_deflated_loss")):
            expected = tuple(fsum(getattr(net, label)[p] for net in by_net.values())
                             for p in range(len(weights.path_ids)))
            if (tuple(getattr(self, label)) != expected
                    or getattr(self, expected_label) != _conditional_mean(expected, weights.weights)):
                raise ValueError("conditional total must equal the sum of individual legal net losses")
            object.__setattr__(self, label, expected)
        object.__setattr__(self, "closeout_numeraires", numeraires)
        object.__setattr__(self, "by_netting_set", MappingProxyType(by_net))


def _conditional_mean(values, weights):
    value = fsum(v*w for v, w in zip(values, weights, strict=True))
    if not isfinite(value):
        raise ValueError("conditional loss must be finite")
    return value
