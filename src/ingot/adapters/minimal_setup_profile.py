"""Semantic capability probe for the bounded joint EUR/GBP path route."""
from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

MINIMAL_SETUP_MARKET_ROLES = ("lgmcalibration", "fxcalibration", "pricing", "simulation")


def minimal_setup_profile_matches(
    ore_xml: Path, *, working_directory: Path | None = None,
) -> bool:
    """Recognize the diagnostic shape without pinning an entrypoint.

    The full request resolver remains authoritative for values, selectors,
    engines, dates, and output constraints.
    """
    try:
        root = ET.parse(Path(ore_xml)).getroot()
        if root.tag != "ORE":
            return False
        analytics = {node.get("type", "").strip(): node
                     for node in root.findall("./Analytics/Analytic")}
        if not {"npv", "simulation", "xva"}.issubset(analytics):
            return False
        npv_names = {node.get("name", "").strip()
                     for node in analytics["npv"].findall("./Parameter")}
        if npv_names & {"additionalResults", "additionalResultsReportPrecision"}:
            return False
        market_names = {node.get("name", "").strip()
                        for node in root.findall("./Markets/Parameter")}
        if len(market_names & set(MINIMAL_SETUP_MARKET_ROLES)) < 3:
            return False

        setup = {node.get("name", "").strip(): (node.text or "").strip()
                 for node in root.findall("./Setup/Parameter")}
        input_value = setup.get("inputPath", "")
        if not input_value:
            return False
        base = Path.cwd() if working_directory is None else Path(working_directory)
        input_path = Path(input_value)
        input_root = (input_path if input_path.is_absolute() else base / input_path).resolve()

        simulation_parameters = {
            node.get("name", "").strip(): (node.text or "").strip()
            for node in analytics["simulation"].findall("./Parameter")
        }
        simulation_file = simulation_parameters.get("simulationConfigFile", "")
        model_matches = False
        if simulation_file:
            ref = Path(simulation_file)
            config_path = ref if ref.is_absolute() else input_root / ref
            if config_path.is_file() and not config_path.is_symlink():
                model = ET.parse(config_path).getroot()
                currencies = tuple((node.text or "").strip()
                                   for node in model.findall(
                                       "./CrossAssetModel/Currencies/Currency"))
                model_matches = (
                    (model.findtext("./Parameters/Grid") or "").strip() == "81,6M"
                    and (model.findtext("./Parameters/Calendar") or "").strip() == "EUR,GBP"
                    and (model.findtext("./CrossAssetModel/DomesticCcy") or "").strip() == "EUR"
                    and currencies == ("EUR", "GBP"))

        # Either semantic signal keeps malformed references on the bounded
        # route so the full resolver can report them as invalid.
        portfolio_file = setup.get("portfolioFile", "")
        portfolio_matches = False
        if portfolio_file:
            ref = Path(portfolio_file)
            portfolio_path = ref if ref.is_absolute() else input_root / ref
            if portfolio_path.is_file() and not portfolio_path.is_symlink():
                portfolio = ET.parse(portfolio_path).getroot()
                trades = portfolio.findall("./Trade")
                portfolio_matches = (
                    len(trades) == 1
                    and (trades[0].findtext("./TradeType") or "").strip().casefold() == "swap")

        return model_matches or portfolio_matches
    except (OSError, ET.ParseError, ValueError, TypeError):
        return False


__all__ = ["MINIMAL_SETUP_MARKET_ROLES", "minimal_setup_profile_matches"]
