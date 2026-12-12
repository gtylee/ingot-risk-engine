"""Source-configured ORE observation-grid exercise diagnostics.

This route retains the native ordered stream and implements next-observation
exercise with native fixing backfills and scenario normal volatility decay.
The exact contractual-date independent policy remains separately available.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Mapping
from types import MappingProxyType
from xml.etree import ElementTree as ET

import numpy as np
import QuantLib as ql

from ingot.adapters.scenario_inputs.exposure_exercise_credit import ExerciseCsaSource
from ingot.adapters.scenario_inputs.exposure_linear_calibrated import ExposureLinearCalibratedRun
from ingot.adapters.scenario_inputs.exposure_linear_mark_types import ExposureLinearPortfolioMarks
from ingot.exposure import (
    CreditInputs, DeflatedExposureProfiles, DiscountedMarkCube, ExposureProfiles,
    NettingAssignments, NumerairePaths, XvaResult,
)
from ingot.scenario_pricing.ore_observation_exercise import ObservationExerciseMarks

if TYPE_CHECKING:
    from ingot.adapters.scenario_inputs.exposure_recorded_bermudan_active import RecordedBermudanActiveCsa


@dataclass(frozen=True, slots=True)
class ObservationExercisePartition:
    """Selected exercise marks with their caller's exact scenario identity."""
    marks: ExposureLinearPortfolioMarks
    exercises: Mapping[str, ObservationExerciseMarks]
    excluded: Mapping[str, str]
    native_wrapper_noncontractual_trades: tuple[str, ...]
    source: ExposureLinearCalibratedRun

    def __post_init__(self):
        exercises, excluded = dict(self.exercises), dict(self.excluded)
        if (not self.marks or set(exercises) != set(self.marks) or excluded
                or self.marks.identity != self.source.calibrated_run.pricing_market.paths.identity
                or self.marks.model_spec_fingerprint != self.source.calibrated_run.pricing_market.paths.model_spec_fingerprint):
            raise ValueError("exercise partition must cover selected trades on caller scenarios")
        object.__setattr__(self, "exercises", MappingProxyType(exercises))
        object.__setattr__(self, "excluded", MappingProxyType(excluded))


@dataclass(frozen=True, slots=True)
class ObservationExerciseExposure:
    dates: tuple[date, ...]
    marks: Mapping[str, np.ndarray]
    deflated_marks: Mapping[str, np.ndarray]
    exercises: Mapping[str, ObservationExerciseMarks]
    raw_exposures: Mapping[str, ExposureProfiles]
    adjustments: Mapping[str, XvaResult]
    complete_netting_sets: tuple[str, ...]
    excluded: Mapping[str, str]
    numeraires: NumerairePaths
    source_sha256: Mapping[str, str]
    option_calibrations: Mapping[str, TradeCoterminalCalibration]
    assignments: NettingAssignments
    source_netting_sets: tuple[str, ...]
    stored_discounted_cube: DiscountedMarkCube
    profiles_by_trade: Mapping[str, DeflatedExposureProfiles]
    profiles_by_netting_set: Mapping[str, DeflatedExposureProfiles]
    credit_by_netting_set: Mapping[str, CreditInputs]
    maturity_by_trade: Mapping[str, date]
    discount_factors: tuple[float, ...]
    discount_reference: str
    source: ExposureLinearCalibratedRun
    csa_source: ExerciseCsaSource
    native_wrapper_noncontractual_trades: tuple[str,...] = ()
    recorded_cash_payments: Mapping[str, tuple[tuple[str, date, float], ...]] = field(
        default_factory=lambda: MappingProxyType({}))
    recorded_physical_payments: Mapping[str, tuple[tuple[str, date, tuple[float, ...]], ...]] = field(
        default_factory=lambda: MappingProxyType({}))
    active_csa: RecordedBermudanActiveCsa | None = None
    scope: str = "native_observation_physical_and_immediate_cash_exercise_and_linear_marks"


def _qdate(day):
    return ql.Date(day.day, day.month, day.year)


def _require_simple_compounded_overnight(floating_data):
    """Reject ORE ON features outside the native-backed Bermudan slice."""
    averaged=(floating_data.findtext("IsAveraged") or "false").strip().lower()
    include_spread=(floating_data.findtext("IncludeSpread") or "false").strip().lower()
    lookback=(floating_data.findtext("Lookback") or "0D").strip().upper()
    cutoff=(floating_data.findtext("RateCutoff") or "0").strip()
    in_arrears=(floating_data.findtext("IsInArrears") or "true").strip().lower()
    if (averaged not in {"false","0","no"} or include_spread not in {"false","0","no"}
            or lookback not in {"0D","0 DAYS","0 DAY"} or cutoff not in {"0",""}
            or in_arrears not in {"true","1","yes"}
            or floating_data.findall("Caps/Cap") or floating_data.findall("Floors/Floor")
            or (floating_data.findtext("LastRecentPeriod") or "").strip()
            or (floating_data.findtext("LastRecentPeriodCalendar") or "").strip()):
        raise ValueError("Bermudan ON supports only uncapped simple compounding without lookback or cutoff")


def _volatility_inputs(assembly, currency):
    source = ET.parse(assembly.source_files["simulationFile"]).getroot()
    vol = source.find("./Market/SwaptionVolatilities")
    if (vol is None or vol.findtext("Simulate") != "false"
            or currency not in [node.text for node in vol.findall("./Currencies/Currency")]):
        raise ValueError("native observation option lane needs a configured unsimulated normal swaption surface")
    role = assembly.roles["simulation"].selector
    selection = role.objects.get("SwaptionVolatilities")
    reference = selection.values.get(currency) if selection else None
    resolved = assembly.ccs_calibration_market.swaption_surfaces.get(reference)
    if resolved is None:
        raise ValueError("selected simulation swaption surface was not assembled")
    surface = resolved.surface
    if surface.volatilityType() != ql.Normal:
        raise ValueError("native observation option lane needs normal ATM swaption volatility")
    decay = vol.findtext("ReactionToTimeDecay")
    if decay not in {"ForwardVariance", "ConstantVariance"}:
        raise ValueError("native observation option lane requires explicit supported volatility decay")
    engine = ET.parse(assembly.source_files["pricingEnginesFile"]).getroot()
    selected = engine.find("./Product[@type='EuropeanSwaption']")
    if selected is None or selected.findtext("Model") != "BlackBachelier" or selected.findtext("Engine") != "BlackBachelierSwaptionEngine":
        raise ValueError("native observation European lane requires selected Black/Bachelier engine")
    return surface, decay
