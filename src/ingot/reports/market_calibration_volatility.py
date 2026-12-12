"""ORE calibration detail schema for the no-grid volatility subset."""
from __future__ import annotations

from dataclasses import dataclass

from ingot.reports.market_calibration import MARKET_CALIBRATION_COLUMNS
from ingot.reports.schema import csv_report, name

SCOPED_VOL_CALIBRATION_FILENAME = "todaysmarketcalibration_volatility_scoped.csv"


def _calendar_label(label: str) -> None:
    # QuantLib's joint-calendar label legitimately contains commas.
    if not isinstance(label, str) or not label.strip() or any(c in label for c in "\r\n"):
        raise ValueError("volatility calendar label is invalid")


@dataclass(frozen=True, slots=True)
class IrVolatilityCalibration:
    """Metadata of a successfully built, sourced optionlet or swaption surface."""

    reference: str
    day_counter: str
    calendar: str
    volatility_type: str
    underlying_index_tenor: str | None = None

    def __post_init__(self) -> None:
        parts = self.reference.split("/")
        if (len(parts) != 3 or parts[0] not in {"CapFloorVolatility", "SwaptionVolatility"}
                or not all(parts) or (parts[0] == "CapFloorVolatility") !=
                (self.underlying_index_tenor is not None)):
            raise ValueError("invalid IR volatility reference or index tenor")
        name(self.reference, "volatility reference")
        name(self.day_counter, "volatility day counter")
        _calendar_label(self.calendar)
        if self.volatility_type not in {"Normal", "ShiftedLognormal"}:
            raise ValueError("unrecognized native output volatility type")
        if self.underlying_index_tenor is not None:
            name(self.underlying_index_tenor, "underlying index tenor")


@dataclass(frozen=True, slots=True)
class FxAtmVolatilityCalibration:
    """Built FX ATM metadata with pinned implicit ORE FX option conventions."""

    reference: str
    day_counter: str
    calendar: str

    def __post_init__(self) -> None:
        parts = self.reference.split("/")
        if len(parts) != 4 or parts[0] != "FXVolatility" or not all(parts):
            raise ValueError("invalid FX volatility reference")
        name(self.reference, "volatility reference")
        name(self.day_counter, "volatility day counter")
        _calendar_label(self.calendar)

    @property
    def object_id(self) -> tuple[tuple[str, ...], ...]:
        return self.reference.rsplit("/", 1)[-1]


def volatility_calibration_detail_rows(
    rates: tuple[IrVolatilityCalibration, ...],
    fx: tuple[FxAtmVolatilityCalibration, ...],
) -> str:
    """Use physical identities and ORE field order, with no synthetic grid data."""
    if (len({surface.reference for surface in rates}) != len(rates)
            or len({surface.object_id for surface in fx}) != len(fx)):
        raise ValueError("duplicated volatility calibration report identities")
    rows: list[tuple[str, ...]] = []

    def add(family: str, identity: str, label: str, value: str, *,
            kind: str = "string", key: str = "") -> None:
        rows.append((family, identity, label, key, "", "", kind, value))

    # ORE's true with no effective grid is a report sentinel, not a test.
    for surface in sorted(fx, key=lambda s: s.reference):
        for label, value in (
            ("dayCounter", surface.day_counter), ("calendar", surface.calendar),
            ("atmType", "AtmDeltaNeutral"), ("deltaType", "Spot"),
            ("longTermAtmType", "AtmDeltaNeutral"), ("longTermDeltaType", "Fwd"),
            ("switchTenor", "2Y"), ("riskReversalInFavorOf", "Call"),
            ("butterflyStyle", "Broker"),
        ):
            add("fxVol", surface.object_id, label, value)
        add("fxVol", surface.object_id, "isArbitrageFree", "true", kind="bool")
    for surface in sorted(rates, key=lambda s: s.reference):
        ref = surface.reference
        add("irVol", ref, "dayCounter", surface.day_counter)
        add("irVol", ref, "calendar", surface.calendar)
        add("irVol", ref, "isArbitrageFree", "true", kind="bool")
        add("irVol", ref, "volatilityType", surface.volatility_type)
        if surface.underlying_index_tenor is not None:
            add("irVol", ref, "tenor", surface.underlying_index_tenor, key="0")
    return tuple(rows)


def render_volatility_calibration(
    rates: tuple[IrVolatilityCalibration, ...], fx: tuple[FxAtmVolatilityCalibration, ...],
) -> str:
    return csv_report(MARKET_CALIBRATION_COLUMNS, volatility_calibration_detail_rows(rates, fx))
