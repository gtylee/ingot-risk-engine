"""Resolve a source equity option and current sensitivity market inputs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from ingot.adapters.ore_run_validation import validate_run_configuration
from ingot.adapters.ore_xml import _date_ore, _param, _resolve, _single_text
from ingot.adapters.risk_inputs.market_risk_scope import _active_analytic_nodes, _parameters, _safe_input_file
from ingot.adapters.risk_inputs.ore_par_instruments import par_controls
from ingot.domain import RunRequest, ValuationContext
from ingot.domain.equity_option import EquityOptionContract
from ingot.sensitivity.types import UnsupportedSensitivityError


@dataclass(frozen=True, slots=True)
class EquityRiskTerms:
    contract: EquityOptionContract
    premium: float
    premium_date: date | None


@dataclass(frozen=True, slots=True)
class EquityRiskSource:
    entrypoint: Path
    request: RunRequest
    sensitivity_file: Path
    simulation_file: Path
    terms: tuple[EquityRiskTerms, ...]
    excluded_trades: tuple[str, ...]
    align_pillars: bool
    threshold: float
    source_files: tuple[tuple[str, Path], ...]
    source_sha256: tuple[tuple[str, str], ...]

    def require_current(self):
        if tuple((name, sha256(path.read_bytes()).hexdigest())
                 for name, path in self.source_files) != self.source_sha256:
            raise UnsupportedSensitivityError("source equity risk inputs changed during repricing")


def _option_date(value: str) -> date:
    try:
        return _date_ore(value, "equity option")
    except ValueError:
        return datetime.strptime(value, "%d/%m/%Y").date()


def _terms(node: ET.Element) -> EquityRiskTerms:
    data = node.find("EquityOptionData")
    if data is None:
        raise UnsupportedSensitivityError("missing equity option contract")
    option = data.find("OptionData")
    if option is None or set(c.tag for c in data) - {"OptionData", "Name", "Currency", "Strike", "Quantity"}:
        raise UnsupportedSensitivityError("unsupported equity option contract controls")
    if set(c.tag for c in option) - {"LongShort", "OptionType", "Style", "Settlement",
                                      "PayOffAtExpiry", "ExerciseDates", "PremiumAmount",
                                      "PremiumCurrency", "PremiumPayDate", "Premiums"}:
        raise UnsupportedSensitivityError("unsupported equity exercise or premium controls")
    exercise = option.findall("./ExerciseDates/ExerciseDate")
    if len(exercise) != 1 or not exercise[0].text:
        raise UnsupportedSensitivityError("equity option requires one configured expiry")
    position = _single_text(option, "LongShort", "equity option position")
    if position not in {"Long", "Short"}:
        raise UnsupportedSensitivityError("invalid equity option position")
    payoff = (option.findtext("PayOffAtExpiry") or "false").casefold()
    if payoff not in {"true", "false", "y", "n", "1", "0"}:
        raise UnsupportedSensitivityError("invalid equity payoff flag")
    envelope = node.find("Envelope")
    cp = _single_text(envelope, "CounterParty", "equity counterparty")
    ns = envelope.findtext("NettingSetId") or cp
    contract = EquityOptionContract(
        node.get("id"), cp, ns, _single_text(data, "Name", "equity underlying"),
        _single_text(data, "Currency", "equity currency"),
        _option_date(exercise[0].text), _single_text(option, "OptionType", "equity option type"),
        float(_single_text(data, "Strike", "equity option strike")),
        float(_single_text(data, "Quantity", "equity option quantity")),
        1 if position == "Long" else -1,
        _single_text(option, "Style", "equity exercise style"),
        _single_text(option, "Settlement", "equity settlement"))
    modern = option.find("Premiums")
    if modern is not None:
        if any(option.find(field) is not None for field in
               ("PremiumAmount", "PremiumCurrency", "PremiumPayDate")):
            raise UnsupportedSensitivityError("ambiguous legacy and structured equity premiums")
        if modern.attrib or len(modern) != 1 or modern[0].tag != "Premium" or modern[0].attrib:
            raise UnsupportedSensitivityError("equity scope supports one explicit premium")
        payment = modern[0]
        if (sorted(child.tag for child in payment) != ["Amount", "Currency", "PayDate"]
                or any(child.attrib or len(child) for child in payment)):
            raise UnsupportedSensitivityError("unsupported structured equity premium fields")
        premium = float(_single_text(payment, "Amount", "equity premium amount"))
        premium_currency = _single_text(payment, "Currency", "equity premium currency")
        payment_date = _single_text(payment, "PayDate", "equity premium payment date")
    else:
        premium = float(option.findtext("PremiumAmount") or "0")
        premium_currency = option.findtext("PremiumCurrency")
        payment_date = option.findtext("PremiumPayDate")
    if not isfinite(premium) or premium < 0:
        raise UnsupportedSensitivityError("equity premium must be finite and nonnegative")
    premium_date = None
    if premium:
        if premium_currency != contract.currency or not payment_date:
            raise UnsupportedSensitivityError("equity premium requires matching currency and date")
        premium_date = _option_date(payment_date)
    elif premium_currency is not None or payment_date is not None:
        raise UnsupportedSensitivityError("incomplete zero-premium terms")
    return EquityRiskTerms(contract, premium, premium_date)


def build_equity_risk_source(
    ore_xml: Path, *, require_terms: bool = True, require_par_reporting: bool = True,
) -> EquityRiskSource:
    entry = Path(ore_xml).resolve()
    root = ET.parse(entry).getroot()
    case = entry.parent.parent if entry.parent.name.casefold() == "input" else entry.parent
    setup = root.find("Setup")
    if root.tag != "ORE" or setup is None:
        raise UnsupportedSensitivityError("equity risk requires the ORE entrypoint")
    input_dir = _resolve(case, _param(setup, "inputPath"))
    output_dir = _resolve(case, _param(setup, "outputPath"))
    validate_run_configuration(root, input_dir, output_dir, analytic_scope=frozenset({"npv"}))
    active = {node.get("type"): node for node in _active_analytic_nodes(root)}
    if not {"npv", "sensitivity"} <= set(active):
        raise UnsupportedSensitivityError("equity risk requires NPV and sensitivity analytics")
    npv = _parameters(active["npv"], "NPV")
    controls = _parameters(active["sensitivity"], "sensitivity")
    par, align = par_controls(controls)
    if require_par_reporting and not par:
        raise UnsupportedSensitivityError("equity risk scope uses configured native par reporting")
    sens = _safe_input_file(input_dir, controls.get("sensitivityConfigFile", ""), "sensitivity")
    sim = _safe_input_file(input_dir, controls.get("marketConfigFile", ""), "simulation")
    asof = _date_ore(_param(setup, "asofDate"), "valuation")
    fixing = _param(setup, "fixingDataFile", "")
    request = RunRequest(
        ValuationContext(asof, npv["baseCurrency"]), (), input_dir, output_dir,
        _resolve(input_dir, _param(setup, "marketDataFile")),
        _resolve(input_dir, fixing) if fixing else None,
        _resolve(input_dir, _param(setup, "curveConfigFile")),
        _resolve(input_dir, _param(setup, "conventionsFile")),
        _resolve(input_dir, _param(setup, "marketConfigFile")),
        _param(root.find("Markets"), "pricing"), {"npv": npv["outputFileName"]})
    engine_path = _safe_input_file(input_dir, controls.get("pricingEnginesFile", "") or
                                   _param(setup, "pricingEnginesFile"), "equity pricing engine")
    engines = ET.parse(engine_path).getroot().findall(".//Product[@type='EquityOption']")
    if (len(engines) != 1 or engines[0].findtext("Model") != "BlackScholesMerton"
            or engines[0].findtext("Engine") != "AnalyticEuropeanEngine"
            or (engines[0].find("ModelParameters") is not None
                and len(engines[0].find("ModelParameters")))):
        raise UnsupportedSensitivityError("unsupported source equity option engine")
    portfolio_path = _safe_input_file(input_dir, _param(setup, "portfolioFile"), "portfolio")
    portfolio = ET.parse(portfolio_path).getroot()
    ids = [node.get("id") for node in portfolio.findall("Trade")]
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise UnsupportedSensitivityError("source portfolio requires unique equity trade identities")
    terms, excluded = [], []
    for node in portfolio.findall("Trade"):
        if node.findtext("TradeType") == "EquityOption":
            terms.append(_terms(node))
        else:
            excluded.append(node.get("id"))
    if require_terms and not terms:
        raise UnsupportedSensitivityError("no supported source equity options")
    if any(t.contract.expiry <= asof for t in terms):
        raise UnsupportedSensitivityError("equity risk requires live option expiry")
    threshold = float(controls.get("outputSensitivityThreshold", "0"))
    if not isfinite(threshold) or threshold < 0:
        raise UnsupportedSensitivityError("invalid equity risk publication threshold")
    if _param(setup, "implyTodaysFixings", "N") != "N":
        raise UnsupportedSensitivityError("equity risk scope does not imply today's fixings")
    if _param(setup, "dividendDataFile", ""):
        raise UnsupportedSensitivityError("announced dividend histories are outside this equity scope")
    paths = (("ore_xml", entry), ("portfolio_file", portfolio_path), ("pricing_engines_file", engine_path),
             ("market_config_file", request.market_config_file), ("curve_config_file", request.curve_config_file),
             ("conventions_file", request.conventions_file), ("market_data_file", request.market_data_file),
             ("sensitivity_file", sens), ("simulation_file", sim))
    if request.fixing_data_file is not None:
        paths += (("fixing_data_file", request.fixing_data_file),)
    hashes = tuple((name, sha256(path.read_bytes()).hexdigest()) for name, path in paths)
    return EquityRiskSource(entry, request, sens, sim, tuple(terms), tuple(excluded), align, threshold, paths, hashes)
