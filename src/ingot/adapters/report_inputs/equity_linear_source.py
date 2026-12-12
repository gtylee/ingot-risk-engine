"""Strict raw ORE source controls for the single-name linear equity slice."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

from ingot.adapters.original_cli_source import _case_root
from ingot.adapters.ore_run_validation import (
    _parameters, validate_pricing_engines, validate_run_configuration,
)
from ingot.adapters.ore_xml import _date_ore, _resolve, _single_text
from ingot.adapters.report_inputs.ore_request import read_ore_report_request
from ingot.adapters.risk_inputs.market_risk_scope import _safe_input_file
from ingot.adapters.risk_inputs.ore_equity_risk_source import _terms
from ingot.adapters.source_binding import BoundSourceFile, bind_source_file
from ingot.domain.equity_forward import EquityForwardContract
from ingot.domain.equity_option import EquityOptionContract
from ingot.errors import UnsupportedInputError
from ingot.ore_definitions.npv import parse_npv_report_config
from ingot.reports.publication import report_filename

EquityContract = EquityForwardContract | EquityOptionContract


@dataclass(frozen=True, slots=True)
class EquityLinearTrade:
    contract: EquityContract
    premium: float = 0.0
    premium_date: date | None = None

    @property
    def maturity(self) -> date:
        return (self.contract.expiry if isinstance(self.contract, EquityOptionContract)
                else self.contract.maturity)

    @property
    def trade_type(self) -> str:
        return "EquityOption" if isinstance(self.contract, EquityOptionContract) else "EquityForward"


@dataclass(frozen=True, slots=True)
class EquityLinearSource:
    root: ET.Element
    files: Mapping[str, BoundSourceFile]
    asof: date
    currency: str
    name: str
    trades: tuple[EquityLinearTrade, ...]
    reports: Mapping[str, str]
    analytics: tuple[str, ...]
    threshold: float
    provenance: str

    def require_current(self) -> None:
        if any(bind_source_file(file.path, role).sha256 != file.sha256
               for role, file in self.files.items()):
            raise UnsupportedInputError("equity raw inputs changed during reporting")


def _fields(node: ET.Element, required: set[str], optional: set[str] | None = None,
            *, attributes: set[str] | None = None) -> None:
    names = [child.tag for child in node]
    if (set(node.attrib) != (attributes or set()) or len(names) != len(set(names))
            or not required <= set(names) or set(names) - required - (optional or set())):
        raise UnsupportedInputError(f"unsupported or missing {node.tag} fields")


def _text_fields(node: ET.Element, only: set[str]) -> None:
    if any(child.attrib or len(child) for child in node if child.tag in only):
        raise UnsupportedInputError(f"{node.tag} values must be plain text")


def _portfolio(root: ET.Element, asof: date, currency: str) -> tuple[EquityLinearTrade, ...]:
    if root.tag != "Portfolio" or root.attrib or not len(root):
        raise UnsupportedInputError("equity requires a nonempty ORE Portfolio")
    result: list[EquityLinearTrade] = []
    for row in root:
        kind = _single_text(row, "TradeType", "equity trade type")
        if row.tag != "Trade" or kind not in {"EquityForward", "EquityOption"}:
            raise UnsupportedInputError("equity slice supports only EquityForward and EquityOption")
        _fields(row, {"TradeType", "Envelope", kind + "Data"}, attributes={"id"})
        _text_fields(row, {"TradeType"})
        envelope = row.find("Envelope")
        _fields(envelope, {"CounterParty", "NettingSetId"})
        _text_fields(envelope, {"CounterParty", "NettingSetId"})
        common = {"Name", "Currency", "Strike", "Quantity"}
        data = row.find(kind + "Data")
        if kind == "EquityOption":
            _fields(data, common | {"OptionData"})
            _text_fields(data, common)
            spec = data.find("OptionData")
            choices = {"LongShort", "OptionType", "Style", "Settlement"}
            _fields(spec, choices | {"ExerciseDates"}, {"Premiums"})
            _text_fields(spec, choices)
            if spec.findtext("Style") != "European":
                raise UnsupportedInputError("equity requires native European style")
            if spec.findtext("OptionType") not in {"Call", "Put"}:
                raise UnsupportedInputError("equity requires native Call or Put option type")
            if spec.findtext("Settlement") != "Cash":
                raise UnsupportedInputError("equity option pricing requires cash settlement")
            exercise = spec.find("ExerciseDates")
            _fields(exercise, {"ExerciseDate"})
            _text_fields(exercise, {"ExerciseDate"})
            parsed = _terms(row)
            trade = EquityLinearTrade(parsed.contract, parsed.premium, parsed.premium_date)
        else:
            required = common | {"Maturity", "LongShort", "StrikeCurrency"}
            _fields(data, required)
            _text_fields(data, required)
            position = _single_text(data, "LongShort", "equity forward position")
            local = _single_text(data, "Currency", "equity forward currency")
            if position not in {"Long", "Short"} or data.findtext("StrikeCurrency") != local:
                raise UnsupportedInputError("equity forward requires long/short and same-currency strike")
            trade = EquityLinearTrade(EquityForwardContract(
                trade_id=row.get("id"),
                counterparty=_single_text(envelope, "CounterParty", "equity counterparty"),
                netting_set=_single_text(envelope, "NettingSetId", "equity netting set"),
                underlying_id=_single_text(data, "Name", "equity underlying"),
                currency=local,
                maturity=_date_ore(_single_text(data, "Maturity", "equity maturity"), "equity maturity"),
                strike=float(_single_text(data, "Strike", "equity strike")),
                quantity=float(_single_text(data, "Quantity", "equity quantity")),
                position=1 if position == "Long" else -1,
            ))
        if trade.contract.currency != currency or trade.maturity <= asof:
            raise UnsupportedInputError("equity slice requires future trades in reporting currency")
        if trade.premium_date is not None and not asof < trade.premium_date <= trade.maturity:
            raise UnsupportedInputError("equity option premium date must be future and on or before expiry")
        result.append(trade)
    if (len({trade.contract.underlying_id for trade in result}) != 1
            or len({trade.contract.trade_id for trade in result}) != len(result)):
        raise UnsupportedInputError("equity book requires one underlying and unique trade identities")
    return tuple(sorted(result, key=lambda trade: trade.contract.trade_id))


def read_equity_linear_source(entry: Path) -> EquityLinearSource:
    first = bind_source_file(entry, "equity ORE entrypoint")
    root = ET.fromstring(first.contents)
    if root.tag != "ORE":
        raise UnsupportedInputError("equity run requires ORE XML")
    _fields(root, {"Setup", "Markets", "Analytics"})
    setup = root.find("Setup")
    values = _parameters(setup, "Setup")
    references = {"conventionsFile", "curveConfigFile", "fixingDataFile", "marketDataFile",
                  "pricingEnginesFile", "marketConfigFile", "portfolioFile"}
    required = references | {"asofDate", "inputPath", "outputPath"}
    if not required <= values.keys() or set(values) - required - {
            "logFile", "logMask", "implyTodaysFixings", "observationModel"}:
        raise UnsupportedInputError("unrepresented equity ORE Setup controls")
    if values.get("implyTodaysFixings", "N").upper() != "N":
        raise UnsupportedInputError("equity slice does not imply today's fixings")

    case = _case_root(entry)
    inputs = _resolve(case, values["inputPath"])
    outputs = _resolve(case, values["outputPath"])
    files = {"entrypoint": first}

    def bind(role: str, value: str) -> BoundSourceFile:
        path = _safe_input_file(inputs, value, role)
        if (inputs / value).is_symlink():
            raise UnsupportedInputError(f"{role} may not be a symlink")
        result = bind_source_file(path, role)
        files[role] = result
        return result

    for role in sorted(references):
        bind(role, values[role])
    analytics = read_ore_report_request(root).active_by_name
    if not {"npv"} <= analytics.keys() or set(analytics) - {"npv", "cashflow", "sensitivity"}:
        raise UnsupportedInputError("equity slice supports NPV, cashflow and zero-factor sensitivity only")
    validate_run_configuration(root, inputs, outputs, analytic_scope=frozenset({"npv", "cashflow"}))
    npv = parse_npv_report_config(root)
    if not npv.base_currency or npv.additional_results:
        raise UnsupportedInputError("equity requires explicit report currency and no additional results")
    asof = _date_ore(values["asofDate"], "equity asof")
    trades = _portfolio(ET.fromstring(files["portfolioFile"].contents), asof, npv.base_currency)
    validate_pricing_engines(setup, inputs, {trade.trade_type for trade in trades})
    reports = {"npv": npv.resolved_output_file_name}
    threshold = 0.0
    if "cashflow" in analytics:
        reports["cashflow"] = analytics["cashflow"].output_file("flows.csv")
    if "sensitivity" in analytics:
        settings = _parameters(root.find("./Analytics/Analytic[@type='sensitivity']"), "sensitivity")
        controls = {"parSensitivity", "optimiseRiskFactors", "recalibrateModels"}
        allowed = controls | {"active", "marketConfigFile", "sensitivityConfigFile",
                              "pricingEnginesFile", "sensitivityOutputFile", "scenarioOutputFile",
                              "outputSensitivityThreshold"}
        if set(settings) - allowed or any(settings.get(key, "").upper() != "N" for key in controls):
            raise UnsupportedInputError("equity sensitivity requires explicit raw zero-factor controls")
        if not settings.get("marketConfigFile") or not settings.get("sensitivityConfigFile"):
            raise UnsupportedInputError("equity sensitivity requires explicit simulation and shift XML")
        if (settings.get("pricingEnginesFile", values["pricingEnginesFile"])
                != values["pricingEnginesFile"]):
            raise UnsupportedInputError("equity sensitivity pricing engines must match ordinary pricing")
        bind("simulation", settings["marketConfigFile"])
        bind("sensitivity", settings["sensitivityConfigFile"])
        threshold = float(settings.get("outputSensitivityThreshold", "0.0"))
        if not isfinite(threshold) or threshold < 0:
            raise UnsupportedInputError("equity sensitivity requires a valid report threshold")
        reports.update(sensitivity=settings.get("sensitivityOutputFile", "sensitivity.csv"),
                       scenario=settings.get("scenarioOutputFile", "scenario.csv"),
                       sensitivity_config="sensitivity_config.csv")
    if (any(not report_filename(name) for name in reports.values())
            or len({name.casefold() for name in reports.values()}) != len(reports)):
        raise UnsupportedInputError("unsafe or overlapping equity report destination")
    provenance = sha256("".join(file.sha256 for file in files.values()).encode()).hexdigest()
    return EquityLinearSource(
        root, MappingProxyType(files), asof, npv.base_currency, trades[0].contract.underlying_id,
        trades, MappingProxyType(reports), tuple(analytics), threshold, provenance)
