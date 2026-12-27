"""Resolve the separate native CCS pricing, exposure, and report switches."""
from dataclasses import dataclass

from ingot.errors import UnsupportedCcsPaymentControlError
from ingot.reports.ore_request import OreReportRequest, OreReportRequestError, parse_ore_boolean


@dataclass(frozen=True, slots=True)
class CcsPaymentControls:
    ordinary_include_payment_date: bool
    exposure_include_payment_date: bool
    cashflow_include_past: bool


def read_ccs_payment_controls(request: OreReportRequest) -> CcsPaymentControls:
    """Simulation options override Setup individually; Today overrides Reference."""
    def option(parameters, section, name):
        value = parameters.get(name, "").strip()
        if not value:
            return None
        try:
            return parse_ore_boolean(value, f"{section}/{name}")
        except OreReportRequestError as exc:
            raise UnsupportedCcsPaymentControlError(str(exc)) from exc

    names = ("includeTodaysCashFlows", "includeReferenceDateEvents")
    setup = tuple(option(request.setup_parameters, "Setup", name) for name in names)
    ordinary = bool(setup[1] if setup[0] is None else setup[0])
    active = request.active_by_name
    simulation = request.by_name.get("simulation") if {"simulation", "xva"} & active.keys() else None
    overrides = (tuple(option(simulation.parameters, "simulation", name) for name in names)
                 if simulation is not None else (None, None))
    today, reference = tuple((default if override is None else override)
                             for default, override in zip(setup, overrides, strict=True))
    cashflow = active.get("cashflow")
    past = (option(cashflow.parameters, "cashflow", "includePastCashflows")
            if cashflow is not None else None)
    return CcsPaymentControls(ordinary, bool(reference if today is None else today), bool(past))
