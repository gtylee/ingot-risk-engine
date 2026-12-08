"""Resolve ORE FXF/XBS par conventions and their explicit dependencies."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

from ingot.adapters.ore_curve_inputs import _source_convention
from ingot.conventions.indices import resolve_index
from ingot.market.ql_conventions import _bday, _source_calendar
from ingot.risk_factors import RiskFactorKey
from ingot.adapters.risk_inputs.cross_currency_par_valuation import CrossCurrencyParInstrument
from ingot.sensitivity.types import UnsupportedSensitivityError


def _convention(root, identifier, tag):
    node = _source_convention(root, tag, identifier)
    return {child.tag: (child.text or "").strip() for child in node if child.tag != "Id"}


def _flag(value: str) -> bool:
    if value.casefold() in {"y", "true", "1", "yes"}:
        return True
    if value.casefold() in {"n", "false", "0", "no", ""}:
        return False
    raise UnsupportedSensitivityError("invalid cross-currency par convention flag")


def resolve_cross_currency_par_instrument(
    conventions: ET.Element, key: RiskFactorKey, tenor: str, kind: str,
    identifier: str, currency: str, other_currency: str,
) -> CrossCurrencyParInstrument:
    if key.kind != "DISCOUNT_CURVE" or currency == other_currency or not other_currency:
        raise UnsupportedSensitivityError("cross-currency par instrument needs distinct selected currencies")
    if kind == "FXF":
        values = _convention(conventions, identifier, "FX")
        source, target = values.get("SourceCurrency"), values.get("TargetCurrency")
        calendar = _source_calendar(values.get("AdvanceCalendar"))
        days = int(values.get("SpotDays", "-1"))
        roll = _bday("F")  # native makeFxForward uses Calendar::advance defaults
        spread, flat, resettable = None, None, False
    elif kind == "XBS":
        values = _convention(conventions, identifier, "CrossCurrencyBasis")
        resettable = _flag(values.get("IsResettable", ""))
        if resettable and not _flag(values.get("FlatIndexIsResettable", "")):
            raise UnsupportedSensitivityError("only flat-index resettable XBS par conventions are supported")
        if set(values) - {"SettlementDays", "SettlementCalendar", "RollConvention",
                          "FlatIndex", "SpreadIndex", "IsResettable", "FlatIndexIsResettable", "EOM"}:
            raise UnsupportedSensitivityError("unsupported cross-currency par basis coupon controls")
        if _flag(values.get("EOM", "")):
            raise UnsupportedSensitivityError("end-of-month XBS par helper is outside the selected scope")
        spread, flat = values.get("SpreadIndex"), values.get("FlatIndex")
        if not spread or not flat:
            raise UnsupportedSensitivityError("cross-currency par basis requires both configured indices")
        source, target = resolve_index(spread).currency, resolve_index(flat).currency
        calendar = _source_calendar(values.get("SettlementCalendar"))
        days = int(values.get("SettlementDays", "-1"))
        roll = _bday(values.get("RollConvention", ""))
    else:
        raise UnsupportedSensitivityError(f"unsupported cross-currency par helper {kind}")
    if calendar is None or days < 0 or {source, target} != {currency, other_currency}:
        raise UnsupportedSensitivityError("cross-currency par convention differs from selected curve roles")
    return CrossCurrencyParInstrument(
        key, tenor, kind, identifier, currency, source, target, calendar, days,
        roll, spread, flat, resettable)


def cross_currency_par_dependencies(
    sensitivity_file: Path, conventions_file: Path, currencies: set[str], base: str,
) -> tuple[set[str], set[str]]:
    """Close selected discount axes under configured FXF and XBS dependencies."""
    root = ET.parse(sensitivity_file).getroot()
    conventions = ET.parse(conventions_file).getroot()
    required_currencies = set(currencies)
    indices: set[str] = set()
    done: set[str] = set()
    while required_currencies - done:
        currency = sorted(required_currencies - done)[0]
        done.add(currency)
        selected = [node for node in root.findall("./DiscountCurves/DiscountCurve")
                    if node.get("ccy") == currency]
        if len(selected) != 1:
            raise UnsupportedSensitivityError("cross-currency discount par dependency has no unique config")
        par = selected[0].find("ParConversion")
        if par is None:
            raise UnsupportedSensitivityError("selected discount curve has no par helper config")
        other = (par.findtext("OtherCurrency") or base).strip()
        kinds = {kind.strip() for kind in (par.findtext("Instruments") or "").split(",")}
        for kind in kinds.intersection({"FXF", "XBS"}):
            matches = [n.text.strip() for n in par.findall("./Conventions/Convention")
                       if n.get("id") == kind and n.text]
            if len(matches) != 1:
                raise UnsupportedSensitivityError("cross-currency par helper has no unique source convention")
            spec = resolve_cross_currency_par_instrument(
                conventions, RiskFactorKey("DISCOUNT_CURVE", currency, {"pillar": "1Y"}),
                "1Y", kind, matches[0], currency, other)
            required_currencies.update((spec.fx_source, spec.fx_target))
            if spec.spread_index:
                indices.add(spec.spread_index)
            if spec.flat_index:
                indices.add(spec.flat_index)
    return required_currencies, indices
