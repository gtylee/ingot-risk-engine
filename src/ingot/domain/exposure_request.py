"""Public exposure request: financial inputs, sampling, and independent measures."""
from dataclasses import dataclass
from datetime import date
from math import isfinite

from ingot.domain.analytics_request import (
    AnalyticsRequest, AnalyticsSelection, ModelConfiguration, Portfolio, ValuationSettings,
)
from ingot.domain.context import ValuationContext
from ingot.domain.native_analytics import NativeCreditConfiguration, NativeScenarioConfiguration
from ingot.market.native_inputs import MarketConfiguration, MarketInputs


def _probability(x, label):
    if isinstance(x, bool) or not isfinite(x) or not 0 < x < 1:
        raise ValueError(f"{label} must be strictly between zero and one")


@dataclass(frozen=True, slots=True)
class EPE:
    """Expected positive raw netting-set exposure under the LGM simulation measure."""


@dataclass(frozen=True, slots=True)
class ENE:
    """Expected magnitude of negative raw netting-set exposure."""


@dataclass(frozen=True, slots=True)
class CVA:
    """Static independent default integration of once-deflated positive exposure."""


@dataclass(frozen=True, slots=True)
class DVA:
    """Static independent default integration of once-deflated negative exposure."""


@dataclass(frozen=True, slots=True)
class EmpiricalCDF:
    """Invert a weighted empirical survival distribution (no controls)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class DigitalCV:
    """Cross-fitted bounded digital (normal call-spread) control of the tail CDF."""

    folds: int = 4
    half_width: float = .25
    beta_limit: float = 10.

    def __post_init__(self):
        if type(self.folds) is not int or self.folds < 2:
            raise ValueError("DigitalCV requires at least two cross-fit folds")
        if (isinstance(self.half_width, bool) or not isfinite(self.half_width)
                or self.half_width <= 0 or isinstance(self.beta_limit, bool)
                or not isfinite(self.beta_limit) or self.beta_limit <= 0):
            raise ValueError("DigitalCV requires finite positive width and coefficient limit")


@dataclass(frozen=True, slots=True, kw_only=True)
class PFE:
    quantile: float = .95
    method: EmpiricalCDF | DigitalCV = EmpiricalCDF()

    def __post_init__(self):
        _probability(self.quantile, "PFE quantile")
        if not isinstance(self.method, (EmpiricalCDF, DigitalCV)):
            raise TypeError("PFE requires an explicit CDF method")


@dataclass(frozen=True, slots=True)
class NominalMonteCarlo:
    """Independent nominal Gaussian innovations; unit likelihood weights."""


@dataclass(frozen=True, slots=True, kw_only=True)
class DefensiveImportanceSampling:
    """A disjoint nominal pilot fits one fixed Gaussian shift.

    The production draw law is a nominal/shifted normal mixture with an exact
    likelihood ratio. Anchor selection is based solely on the pilot and this
    policy, not on which exposure measures the request happens to include.
    """

    nominal_weight: float = .5
    pilot_paths: int = 128
    tail_quantile: float = .99
    anchor_date: date | None = None
    anchor_netting_set: str | None = None
    minimum_ess_fraction: float = .1

    def __post_init__(self):
        _probability(self.nominal_weight, "nominal mixture weight")
        _probability(self.tail_quantile, "target tail quantile")
        _probability(self.minimum_ess_fraction, "minimum ESS fraction")
        if self.tail_quantile <= .5:
            raise ValueError("importance proposal must target an upper tail")
        if type(self.pilot_paths) is not int or self.pilot_paths < 16:
            raise ValueError("importance sampling requires at least 16 pilot paths")
        if self.anchor_date is not None and type(self.anchor_date) is not date:
            raise TypeError("anchor_date must be a calendar date")
        if self.anchor_netting_set is not None and (
                not isinstance(self.anchor_netting_set, str) or not self.anchor_netting_set):
            raise ValueError("anchor_netting_set must be a nonempty netting-set identifier")


ExposureMeasure = EPE | ENE | PFE | CVA | DVA
ExposureSampling = NominalMonteCarlo | DefensiveImportanceSampling


@dataclass(frozen=True, slots=True, kw_only=True)
class ExposureRequest:
    """One exact valuation experiment; all selected measures share the same marks.

    `paths` is a strict total path valuation budget, including any pilot.
    The retained estimation cube excludes the pilot to avoid adaptive bias.
    This API intentionally uses an IID nominal MC baseline; legacy
    AnalyticsRequest keeps its existing source Sobol bridge and native rank.
    """

    context: ValuationContext
    portfolio: Portfolio
    market: MarketInputs
    market_configuration: MarketConfiguration
    model: ModelConfiguration
    observation_dates: tuple[date, ...]
    paths: int
    seed: int
    measures: tuple[ExposureMeasure, ...] = (EPE(), ENE(), PFE())
    sampling: ExposureSampling = NominalMonteCarlo()
    settings: ValuationSettings = ValuationSettings()
    credit: NativeCreditConfiguration | None = None

    def __post_init__(self):
        measures = tuple(self.measures)
        if not measures or any(not isinstance(m, (EPE, ENE, PFE, CVA, DVA)) for m in measures):
            raise TypeError("one or more typed exposure measures are required")
        keys = [(type(m), m.quantile if isinstance(m, PFE) else None,
                 type(m.method) if isinstance(m, PFE) else None) for m in measures]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate exposure measure")
        if not isinstance(self.sampling, (NominalMonteCarlo, DefensiveImportanceSampling)):
            raise TypeError("typed exposure sampling policy required")
        config = NativeScenarioConfiguration(self.observation_dates, self.paths, self.seed)
        object.__setattr__(self, "observation_dates", config.observation_dates)
        object.__setattr__(self, "measures", measures)
        if config.observation_dates[0] != self.context.asof:
            raise ValueError("observations must start at valuation date")
        pilot = self.sampling.pilot_paths if isinstance(self.sampling, DefensiveImportanceSampling) else 0
        n = self.paths - pilot
        if n < 16:
            raise ValueError("total budget must leave at least 16 production paths after pilot")
        if any(isinstance(m, PFE) and isinstance(m.method, DigitalCV) and m.method.folds > n//4
               for m in measures):
            raise ValueError("DigitalCV requires at least four independent observations per fold")
        needs_credit = any(isinstance(m, (CVA, DVA)) for m in measures)
        if needs_credit and self.credit is None:
            raise ValueError("static credit configuration required when CVA/DVA selected")
        if self.settings.include_settlement_date_flows:
            raise ValueError("exposure requires ex-payment marks")
        # Reuse the native API's same market and model validation.
        self.analytics_request(path_count=self.paths)

    def analytics_request(self, *, path_count: int) -> AnalyticsRequest:
        return AnalyticsRequest(
            context=self.context, portfolio=self.portfolio, market=self.market,
            market_configuration=self.market_configuration, model=self.model,
            settings=self.settings, credit=self.credit,
            scenario=NativeScenarioConfiguration(self.observation_dates, path_count, self.seed),
            analytics=AnalyticsSelection(pricing=False, cashflows=False, exposure=True),
        )
