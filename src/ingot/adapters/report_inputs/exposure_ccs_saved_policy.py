"""Resolve the saved CCS replay XML and CSA controls at the adapter boundary."""
from dataclasses import dataclass
from datetime import date
from typing import Literal, Mapping, cast
from xml.etree import ElementTree as ET

from ingot.adapters.report_inputs.exposure_ccs_xva_source import SourceCCSNettingContract
from ingot.adapters.scenario_inputs.exposure_paired_option_book import ExposurePairedOptionBook
from ingot.collateral.gap_types import MporCashFlowMode
from ingot.conventions.calendars import resolve_calendar
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions import parse_simulation_xml
from ingot.ore_definitions._sobol_options import sobol_options
from ingot.ore_definitions._xml_common import SimulationXmlError
from ingot.ore_definitions.types import Parameters

CalculationType = Literal["Symmetric", "AsymmetricCVA", "AsymmetricDVA", "NoLag"]
MporMode = Literal["ActualDate", "StickyDate"]
_GRID_FIELDS = ("Grid", "Samples", "Seed", "Sequence")
_SOBOL_BRIDGES = {"SobolBrownianBridge", "Burley2020SobolBrownianBridge"}
_SOBOL_SEQUENCES = _SOBOL_BRIDGES | {"Sobol"}
_PAIRED_WEEK_LAGS = {"1W": 7, "2W": 14, "3W": 21}
_VERIFIED_FREQUENCIES = {"1D": 1, "1W": 7, "2W": 14}


def _validate_active_ccs_timing(terms, calculation_type: str, mpor_mode: str, currency: str) -> None:
    # The previously witnessed two-week daily timing remains valid with the
    # other already supported CSA terms. New schedules get a narrower gate
    # rather than claiming parity for previously untested crossed controls.
    if terms.margin_period_days == 14 and terms.call_frequency == terms.post_frequency == "1D":
        return
    if calculation_type != "NoLag":
        raise UnsupportedInputError("extended active CSA timing requires paired ActualDate NoLag")
    frequencies = tuple(_VERIFIED_FREQUENCIES.get(f)
                        for f in (terms.call_frequency, terms.post_frequency))
    if (terms.margin_period_days not in _PAIRED_WEEK_LAGS.values()
            or any(days is None or days > terms.margin_period_days for days in frequencies)
            or mpor_mode != "ActualDate" or terms.currency != currency
            or any((terms.threshold_pay, terms.threshold_receive, terms.minimum_transfer_amount_pay,
                    terms.minimum_transfer_amount_receive, terms.independent_amount_held,
                    terms.remuneration_spread_pay, terms.remuneration_spread_receive))):
        raise UnsupportedInputError(
            "active CSA timing requires supported one-to-three-week ActualDate cash settlement")


@dataclass(frozen=True, slots=True)
class SavedCcsReplayPolicy:
    calculation_type: CalculationType | None
    mpor_mode: MporMode
    payment: MporCashFlowMode
    store_flows: bool
    currency: str
    simulation: Parameters
    generator_fields: tuple[str, ...]
    calendar_name: str
    closeout_lag: str | None

    @property
    def paired(self) -> bool:
        return self.calculation_type == "NoLag"

    @property
    def flow_index(self) -> int:
        return 1 + int(self.paired)

    @property
    def depth(self) -> int:
        return self.flow_index + 2 * int(self.store_flows)

    @property
    def applies_gap_flows(self) -> bool:
        return self.mpor_mode == "ActualDate"

    def validate_cube_grid(self, generator_xml: str | None, dates: tuple[date, ...]) -> None:
        node = ET.fromstring(generator_xml) if generator_xml else None
        if (node is None
                or tuple(node.findtext(f"./Parameters/{key}") for key in _GRID_FIELDS) != self.generator_fields
                or node.findtext("./Parameters/MporMode") != self.mpor_mode):
            raise UnsupportedInputError("saved CCS cube generator differs from selected simulation configuration")
        if self.simulation.sequence in _SOBOL_SEQUENCES:
            generator_parameters = node.find("./Parameters")
            assert generator_parameters is not None  # the generator field checks above passed
            try:
                ordering, directions = sobol_options(generator_parameters)
            except SimulationXmlError as exc:
                raise UnsupportedInputError("invalid saved CCS cube Sobol settings") from exc
            if (self.simulation.sequence in _SOBOL_BRIDGES
                    and ordering != self.simulation.ordering):
                raise UnsupportedInputError("saved CCS cube Sobol Ordering differs from selected simulation")
            if directions != self.simulation.direction_integers:
                raise UnsupportedInputError(
                    "saved CCS cube Sobol DirectionIntegers differs from selected simulation")
        grid = self.simulation.date_grid
        if (grid is None or self.calendar_name != node.findtext("./Parameters/Calendar")
                or self.simulation.day_counter != node.findtext("./Parameters/DayCounter")
                or grid.future_pillars != dates):
            raise UnsupportedInputError("saved CCS trade cube dates, calendar or clock differ from selected simulation")
        stored_lag = node.findtext("./Parameters/CloseOutLag")
        if self.paired:
            closeout_grid = grid.close_out_grid
            if (self.closeout_lag not in _PAIRED_WEEK_LAGS
                    or stored_lag != self.closeout_lag or closeout_grid is None
                    or closeout_grid.mode != self.mpor_mode or self.simulation.grid.kind != "uniform"
                    or any(close <= valuation for valuation, close in closeout_grid.valuation_to_close_out)):
                raise UnsupportedInputError("saved CCS NoLag requires the bound paired closeout grid")
        elif any(lag not in (None, "", "0D", "0W") for lag in (self.closeout_lag, stored_lag)):
            raise UnsupportedInputError("saved CCS stored-default mode requires an unpaired grid")
        if self.simulation.day_counter != "Actual/Actual (ISDA)":
            raise UnsupportedInputError("saved CCS XVA requires the native Actual/Actual (ISDA) clock")


def resolve_saved_ccs_replay_policy(
    configured: ET.Element, params: Mapping[str, str], flow_flag: str, asof: date,
    contract: SourceCCSNettingContract,
) -> SavedCcsReplayPolicy:
    mpor_mode = configured.findtext("./Parameters/MporMode", "ActualDate")
    calculation_type = params.get("calculationType")
    try:
        payment = MporCashFlowMode(params.get(
            "mporCashFlowMode", "NonePay" if mpor_mode == "StickyDate" else "BothPay"))
    except ValueError as exc:
        raise UnsupportedInputError("unsupported saved CCS MPOR flow storage or payment mode") from exc
    if (flow_flag not in {"Y", "N"} or mpor_mode not in {"ActualDate", "StickyDate"}
            or params.get("MporMode", mpor_mode) != mpor_mode
            or (mpor_mode == "StickyDate" and (calculation_type != "NoLag"
                or payment != MporCashFlowMode.NONE_PAY or flow_flag != "N"))):
        raise UnsupportedInputError("unsupported saved CCS MPOR flow storage or payment mode")

    if params.get("collateralBalancesFile") and mpor_mode != "ActualDate":
        raise UnsupportedInputError("opening collateral requires paired ActualDate NoLag")
    currency = params["baseCurrency"]
    if contract.active_terms:
        nets = set(contract.counterparty_by_netting_set)
        active = set(contract.active_terms)
        if active - nets:
            raise UnsupportedInputError("active CSA terms must belong to source netting sets")
        if len(nets) > 1 and calculation_type != "NoLag":
            raise UnsupportedInputError("multiple netting sets with active CSA require paired NoLag")
        if calculation_type not in {"Symmetric", "AsymmetricCVA", "AsymmetricDVA", "NoLag"}:
            raise UnsupportedInputError("unsupported active CSA calculation type")
        option_book = isinstance(getattr(contract, "book", None), ExposurePairedOptionBook)
        for terms in contract.active_terms.values():
            nonzero_ia_or_spreads = any((terms.independent_amount_held,
                                        terms.remuneration_spread_pay,
                                        terms.remuneration_spread_receive))
            if nonzero_ia_or_spreads and (calculation_type != "NoLag" or mpor_mode != "ActualDate"
                                         or currency != "EUR" or terms.currency != currency):
                raise UnsupportedInputError(
                    "nonzero fixed independent amount or remuneration spreads require "
                    "paired ActualDate NoLag and an EUR cash CSA with EUR reporting")
            extended_timing = not (terms.margin_period_days == 14
                                   and terms.call_frequency == terms.post_frequency == "1D")
            if (len(nets) > 1 or option_book) and (extended_timing or nonzero_ia_or_spreads):
                raise UnsupportedInputError("extended timing or IA/spreads requires one non-option netting set")
            if option_book and (len(nets) != 1 or terms.currency != currency or currency != "EUR"):
                raise UnsupportedInputError("paired option book requires one EUR cash agreement")
            _validate_active_ccs_timing(terms, calculation_type, mpor_mode, currency)
            if calculation_type == "NoLag":
                nonzero_terms = any((terms.threshold_pay, terms.threshold_receive,
                                     terms.minimum_transfer_amount_pay,
                                     terms.minimum_transfer_amount_receive))
                extended = terms.currency != currency or nonzero_terms
                option_sticky = option_book and mpor_mode == "StickyDate"
                if extended and not option_sticky and (mpor_mode != "ActualDate" or currency != "EUR"
                                 or terms.currency not in {"EUR", "USD"}):
                    raise UnsupportedInputError(
                        "paired NoLag with foreign collateral or nonzero thresholds/MTAs "
                        "requires ActualDate with EUR reporting and an EUR or USD CSA")
    elif flow_flag == "Y" or {"calculationType", "MporMode", "mporCashFlowMode"} & params.keys():
        raise UnsupportedInputError("saved CCS collateral controls require an active agreement")

    if configured.findtext("./CrossAssetModel/DomesticCcy") != currency:
        raise UnsupportedInputError("saved CCS XVA reporting currency must match the model numeraire")
    raw_parameters = configured.find("Parameters")
    fields = tuple(configured.findtext(f"./Parameters/{key}", "") for key in _GRID_FIELDS)
    if raw_parameters is None or not all(fields):
        raise UnsupportedInputError("saved CCS cube generator differs from selected simulation configuration")
    # Resolve only the grid and clock, not the original calibration model.
    grid_source = ET.Element("Simulation")
    grid_source.append(raw_parameters)
    simulation = parse_simulation_xml(grid_source, valuation_date=asof).parameters
    if simulation is None:
        raise UnsupportedInputError("saved CCS replay requires a simulation date grid")
    if calculation_type == "NoLag":
        lag = raw_parameters.findtext("CloseOutLag")
        if (lag not in _PAIRED_WEEK_LAGS or any(terms.margin_period_days != _PAIRED_WEEK_LAGS[lag]
                                                for terms in contract.active_terms.values())
                or (mpor_mode == "StickyDate" and lag != "2W")):
            raise UnsupportedInputError("saved CCS NoLag requires the bound paired closeout grid and matching CSA MPOR")
    return SavedCcsReplayPolicy(
        calculation_type=cast(CalculationType | None, calculation_type),
        mpor_mode=cast(MporMode, mpor_mode), payment=payment, store_flows=flow_flag == "Y",
        currency=currency, simulation=simulation, generator_fields=fields,
        calendar_name=resolve_calendar(simulation.calendar).name(),
        closeout_lag=raw_parameters.findtext("CloseOutLag"),
    )
