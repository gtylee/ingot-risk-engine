"""Formatting helpers for classic XVA sensitivity reports."""

from pathlib import Path
from xml.etree import ElementTree as ET

import QuantLib as ql


def aligned_volatility_keys(assembly, sensitivity) -> frozenset:
    """Return vol factors whose source nodes exist on ORE's simulated axes.

    ORE's XVA detail report emits a realized shift only when the scenario
    generator populated its shift-size map. Volatility entries are populated
    only for exact simulation-node matches.
    """
    shifts = sensitivity.shifts
    root = ET.fromstring(Path(assembly.source_files["xvaSensitivityMarketConfigFile"]).read_bytes())
    market = root.find("./Market")
    if market is None:
        return frozenset()

    def values(section, child):
        node = section.find(child)
        if node is None:
            return set()
        text = ",".join([node.text or "", *(item.text or "" for item in node.iter() if item is not node)])
        return {part.strip() for part in text.split(",") if part.strip()}

    def enabled(section):
        return (section is not None and
                (section.findtext("Simulate", default="false").strip().casefold()
                 in {"true", "y", "yes", "1"}))

    asof = assembly.asof
    q_asof = ql.Date(asof.day, asof.month, asof.year)

    def node_date(tenor):
        try:
            return (q_asof + ql.Period(tenor)).serialNumber()
        except RuntimeError:
            return None

    aligned = set()
    for shift in shifts:
        key = shift.key
        if key.kind == "SWAPTION_VOLATILITY":
            section = market.find("./SwaptionVolatilities")
            if not enabled(section):
                continue
            currency = key.qualifier
            expiry = key.coordinate_value("expiry")
            term = key.coordinate_value("term")
            if (currency not in values(section, "Currencies")
                    or node_date(expiry) is None
                    or node_date(term) is None
                    or node_date(expiry) not in {node_date(x) for x in values(section, "Expiries")}
                    or node_date(term) not in {node_date(x) for x in values(section, "Terms")}
                    or section.findtext("SimulateATMOnly", default="false").strip().casefold()
                       not in {"true", "y", "yes", "1"}
                    or key.coordinate_value("strike") != "ATM"):
                continue
            aligned.add(key)
        elif key.kind == "FX_VOLATILITY":
            section = market.find("./FxVolatilities")
            if not enabled(section):
                continue
            pair = key.qualifier.replace("/", "")
            expiry = key.coordinate_value("expiry")
            simulated_strikes = {0.0}
            surface = section.find("./Surface")
            if surface is not None:
                for axis in ("Moneyness", "StandardDeviations"):
                    for node in surface.findall(axis):
                        if node.get("ccyPair", "") not in {"", pair}:
                            continue
                        try:
                            strikes = {float(part.strip()) for part in (node.text or "").split(",")
                                       if part.strip()}
                        except ValueError:
                            strikes = set()
                        if len(strikes) > 1:
                            simulated_strikes = strikes
            if (pair not in values(section, "CurrencyPairs")
                    or node_date(expiry) is None
                    or node_date(expiry) not in {node_date(x) for x in values(section, "Expiries")}
                    or key.coordinate_value("strike") != "ATM"
                    or 0.0 not in simulated_strikes):
                continue
            aligned.add(key)
    return frozenset(aligned)


def report_shift_size(shift, actual_shift: float, aligned_keys=frozenset()) -> float:
    """Match ORE's classic XVA detail-report shift-size field.

    Pinned ORE's XvaSensitivityAnalyticImpl::createDetailReport reads this
    field from the scenario-generator shift-size map. Volatility factors are
    present only when their exact sensitivity node is on the simulated axes.
    """
    if (shift.key.kind in {"SWAPTION_VOLATILITY", "FX_VOLATILITY"}
            and shift.key not in aligned_keys):
        return 0.0
    return actual_shift
