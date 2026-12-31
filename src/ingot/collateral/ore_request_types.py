"""Immutable contracts for source-bound ORE collateral requests."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math
import re

from .margin_types import CsaTerms
from .ore_request_errors import UnsupportedOreCollateralRequest as _UnsupportedOreCollateralRequest
from .ore_source_evidence import (
    SourceCubeLineage as _SourceCubeLineage,
    SourcePrerequisite as _SourcePrerequisite,
    VerifiedSourceRunEvidence as _VerifiedSourceRunEvidence,
)
from .symmetric_types import MporCloseoutHorizon


@dataclass(frozen=True)
class InitialCollateralRequirement:
    """Synthetic t0 collateral result in raw base-currency units."""

    netting_set_id: str
    value_date: date
    raw_netting_mark: float
    target_collateral: float
    initial_vm: float
    transfer_amount: float
    transfer_mta: float
    currency: str


@dataclass(frozen=True, slots=True)
class OpeningVariationMargin:
    """Signed settled cash VM at the as-of date for one legal netting set."""

    netting_set_id: str
    currency: str
    amount: float

    def __post_init__(self) -> None:
        if (not self.netting_set_id.strip() or not re.fullmatch(r"[A-Z]{3}", self.currency)
                or not math.isfinite(self.amount)):
            raise ValueError("opening variation margin requires a netting set, currency and finite amount")


@dataclass(frozen=True, slots=True)
class OpeningCollateralBalance:
    """As-of settled VM and IM in one active CSA's collateral currency.

    ORE applies IM to the as-of EPE/PFE floor only. It does not seed the
    projected VM account or alter ENE and future MPOR exposure rows.
    """

    netting_set_id: str
    currency: str
    variation_margin: float
    initial_margin: float = 0.0

    def __post_init__(self) -> None:
        if (not self.netting_set_id.strip() or not re.fullmatch(r"[A-Z]{3}", self.currency)
                or not math.isfinite(self.variation_margin)
                or not math.isfinite(self.initial_margin)):
            raise ValueError("opening collateral requires a netting set, currency and finite VM/IM")

    @property
    def vm(self) -> OpeningVariationMargin:
        return OpeningVariationMargin(self.netting_set_id, self.currency, self.variation_margin)


@dataclass(frozen=True)
class NettingSetTerms:
    """Parsed active CSA terms without collapsing directional XML fields."""

    netting_set_id: str
    currency: str
    remuneration_index: str
    threshold_pay: float
    threshold_receive: float
    minimum_transfer_amount_pay: float
    minimum_transfer_amount_receive: float
    independent_amount_held: float
    independent_amount_type: str
    call_frequency: str
    post_frequency: str
    margin_period_of_risk: str
    margin_period_days: int
    remuneration_spread_pay: float
    remuneration_spread_receive: float
    eligible_collateral_currencies: tuple[str, ...]
    active: bool = True
    bilateral: bool = True

    def __post_init__(self):
        if not self.netting_set_id or not self.remuneration_index:
            raise ValueError("netting-set ID and remuneration index are required")
        if not self.independent_amount_type:
            raise ValueError("independent amount type is required")
        code = self.currency.upper()
        if len(code) != 3 or not code.isascii() or not code.isalpha():
            raise ValueError("CSA currency must be a three-letter code")
        object.__setattr__(self, "currency", code)
        amounts = (
            self.threshold_pay, self.threshold_receive,
            self.minimum_transfer_amount_pay, self.minimum_transfer_amount_receive,
            self.independent_amount_held, self.remuneration_spread_pay,
            self.remuneration_spread_receive,
        )
        if any(not math.isfinite(float(x)) for x in amounts):
            raise ValueError("CSA amounts and spreads must be finite")
        if any(float(x) < 0 for x in amounts[:4]):
            raise ValueError("CSA thresholds and MTA must be non-negative")
        if type(self.margin_period_days) is not int or self.margin_period_days < 0:
            raise ValueError("calendar-day MPOR must be a non-negative integer")
        _period_days(self.call_frequency, "call frequency")
        _period_days(self.post_frequency, "post frequency")
        currencies = tuple(x.upper() for x in self.eligible_collateral_currencies)
        if not currencies or any(len(x) != 3 or not x.isascii() or not x.isalpha() for x in currencies):
            raise ValueError("at least one eligible collateral currency is required")
        if len(set(currencies)) != len(currencies):
            raise ValueError("eligible collateral currencies must be unique")
        object.__setattr__(self, "eligible_collateral_currencies", currencies)

    def call_dates(self, asof_date: date, horizon: date) -> tuple[date, ...]:
        """Generate unadjusted calendar-day call dates after t0 through horizon.

        This uses the configured period only. It does not add a holiday calendar
        or interpolate marks onto those dates.
        """
        if type(asof_date) is not date or type(horizon) is not date or horizon < asof_date:
            raise ValueError("call-date horizon must be a date on or after t0")
        return self._dates_for_frequency(self.call_frequency, asof_date, horizon)

    def post_dates(self, asof_date: date, horizon: date) -> tuple[date, ...]:
        """Generate unadjusted calendar-day posting dates through horizon."""
        return self._dates_for_frequency(self.post_frequency, asof_date, horizon)

    @staticmethod
    def _dates_for_frequency(frequency: str, asof_date: date, horizon: date) -> tuple[date, ...]:
        if type(asof_date) is not date or type(horizon) is not date or horizon < asof_date:
            raise ValueError("event-date horizon must be a date on or after t0")
        step_days = _period_days(frequency, "margin event frequency")
        result = []
        day = asof_date + timedelta(days=step_days)
        while day <= horizon:
            result.append(day)
            day += timedelta(days=step_days)
        return tuple(result)

    def closeout_date(self, default_date: date) -> date:
        return self.closeout_horizon.closeout_date(default_date)

    @property
    def closeout_horizon(self) -> MporCloseoutHorizon:
        return MporCloseoutHorizon(self.margin_period_of_risk, self.margin_period_days)

    def initial_collateral_from_t0_mark(
        self,
        raw_netting_mark: float,
        *,
        value_date: date,
    ) -> InitialCollateralRequirement:
        """Apply fixed IA, signed thresholds and directional MTA to a source t0 mark.

        This is available only when no collateral-balance file is configured.
        The initial transfer is settled at t0; no future or pending transfer is
        inferred from the mark.
        """
        if type(value_date) is not date:
            raise ValueError("t0 value_date must be an exact date")
        value = float(raw_netting_mark)
        if not math.isfinite(value):
            raise ValueError("t0 netting mark must be finite")
        support = value + self.independent_amount_held
        target = max(support - self.threshold_receive, 0.0) - max(-support - self.threshold_pay, 0.0)
        mta = self.minimum_transfer_amount_receive if target > 0 else self.minimum_transfer_amount_pay
        transfer = target if target != 0 and abs(target) >= mta else 0.0
        return InitialCollateralRequirement(
            self.netting_set_id, value_date, value, target, transfer, transfer,
            mta, self.currency,
        )

    def to_kernel_terms(
        self,
        *,
        flat_remuneration_rate: float,
        transfer_settlement_lag_days: int,
    ) -> CsaTerms:
        """Adapt only terms representable by the current same-currency VM kernel.

        The caller must provide an explicit flat fallback rate. Receive/pay
        remuneration spreads are retained and applied against balances by sign.
        Parsed source index names do not themselves provide pathwise fixings.
        The source netting XML has no transfer-settlement-lag field, so callers
        must supply that separate convention explicitly; `MarginPeriodOfRisk`
        determines only the default-to-closeout horizon.
        """
        if not self.active or not self.bilateral:
            raise _UnsupportedOreCollateralRequest("only active bilateral CSA terms are supported")
        if self.minimum_transfer_amount_pay != self.minimum_transfer_amount_receive:
            raise _UnsupportedOreCollateralRequest(
                f"netting set {self.netting_set_id} has directional MTA terms not represented by CsaTerms")
        if self.independent_amount_held != 0.0:
            raise _UnsupportedOreCollateralRequest(
                f"netting set {self.netting_set_id} has a non-zero independent amount")
        if self.eligible_collateral_currencies != (self.currency,):
            raise _UnsupportedOreCollateralRequest(
                f"netting set {self.netting_set_id} has collateral currencies outside same-currency cash support")
        if self.call_frequency != self.post_frequency:
            raise _UnsupportedOreCollateralRequest(
                f"netting set {self.netting_set_id} has distinct call/post frequencies not represented by MarginEventSchedule")
        if not math.isfinite(float(flat_remuneration_rate)):
            raise ValueError("flat_remuneration_rate must be finite")
        if type(transfer_settlement_lag_days) is not int or transfer_settlement_lag_days < 0:
            raise ValueError("transfer_settlement_lag_days must be a non-negative integer")
        return CsaTerms(
            threshold_received=self.threshold_receive,
            threshold_posted=self.threshold_pay,
            minimum_transfer_amount=self.minimum_transfer_amount_receive,
            settlement_lag_days=transfer_settlement_lag_days,
            remuneration_rate=float(flat_remuneration_rate),
            currency=self.currency,
            remuneration_spread_pay=self.remuneration_spread_pay,
            remuneration_spread_receive=self.remuneration_spread_receive,
        )


@dataclass(frozen=True)
class OreSymmetricMporRequest:
    """Parsed ORE XVA and CSA request, with unverified runtime prerequisites."""

    asof_date: date
    base_currency: str
    calculation_type: str
    requested_mpor_mode: str | None
    resolved_mpor_mode: str
    mpor_mode_resolution: str
    requested_cashflow_mode: str | None
    resolved_cashflow_mode: str
    cashflow_mode_resolution: str
    pfe_quantile: float
    allocation_method: str
    marginal_allocation_limit: float
    exposure_profiles: bool
    exposure_profiles_by_trade: bool
    cva_requested: bool
    dva_requested: bool
    fva_requested: bool
    collateral_balance_file: str | None
    netting_sets: tuple[NettingSetTerms, ...]
    source_lineage: _SourceCubeLineage
    prerequisites: tuple[_SourcePrerequisite, ...]

    def netting_set(self, netting_set_id: str) -> NettingSetTerms:
        for terms in self.netting_sets:
            if terms.netting_set_id == netting_set_id:
                return terms
        raise KeyError(f"unknown netting set {netting_set_id!r}")

    def call_dates(self, netting_set_id: str, horizon: date) -> tuple[date, ...]:
        return self.netting_set(netting_set_id).call_dates(self.asof_date, horizon)

    def closeout_date(self, netting_set_id: str, default_date: date) -> date:
        return self.netting_set(netting_set_id).closeout_date(default_date)

    def closeout_horizon(self, netting_set_id: str) -> MporCloseoutHorizon:
        return self.netting_set(netting_set_id).closeout_horizon

    def initial_collateral(self, netting_set_id: str, raw_t0_netting_mark: float) -> InitialCollateralRequirement:
        if self.collateral_balance_file is not None:
            raise _UnsupportedOreCollateralRequest(
                "opening collateral from a configured collateralBalancesFile must be loaded explicitly")
        return self.netting_set(netting_set_id).initial_collateral_from_t0_mark(
            raw_t0_netting_mark, value_date=self.asof_date,
        )

    def require_source_prerequisites(self, evidence: _VerifiedSourceRunEvidence | None = None) -> None:
        """Fail closed until generated source artifacts and runtime marks exist.

        A typed source-run bundle can satisfy only the cube, scenario-data and
        producer/consumer lineage prerequisites. Daily marks, collateral index
        paths, t0 marks, horizon and allocation inputs still require their own
        typed runtime producers and are never accepted as arbitrary strings.
        """
        if evidence is not None and not isinstance(evidence, _VerifiedSourceRunEvidence):
            raise _UnsupportedOreCollateralRequest(
                "source prerequisites require VerifiedSourceRunEvidence; truthy strings are not evidence")
        satisfied: set[str] = set()
        if evidence is not None:
            evidence.validate_against(self.source_lineage)
            satisfied = {
                "source_trade_cube_content",
                "source_scenario_data_content",
                "source_run_lineage_verification",
                "market_source_lineage",
            }
        missing = [item for item in self.prerequisites if item.name not in satisfied]
        if missing:
            detail = "; ".join(
                f"{item.name}={item.availability} ({item.source_reference})"
                for item in missing
            )
            raise _UnsupportedOreCollateralRequest(
                "source-bound CSA/MPOR execution is blocked; unavailable prerequisites: " + detail)


def _period_days(value: str, role: str, *, allow_zero: bool = False) -> int:
    pattern = r"(0|[1-9][0-9]*)([DW])" if allow_zero else r"([1-9][0-9]*)([DW])"
    match = re.fullmatch(pattern, value.strip().upper())
    if match is None:
        qualifier = "non-negative" if allow_zero else "positive"
        raise _UnsupportedOreCollateralRequest(f"{role} must be a {qualifier} calendar-day or week period")
    number = int(match.group(1))
    return number if match.group(2) == "D" else number * 7


__all__ = [
    "InitialCollateralRequirement", "NettingSetTerms", "OreSymmetricMporRequest",
]
