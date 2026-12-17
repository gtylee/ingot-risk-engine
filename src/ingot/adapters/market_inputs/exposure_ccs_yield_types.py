"""Shared typed outputs from source-selected CCS yield curve recipes."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import QuantLib as ql

from ingot.market_builders.helper_curve import HelperPillar
from ingot.market_builders.rate_helper_cashflows import RateHelperCashflowGroup


@dataclass(frozen=True, slots=True)
class CcsYieldCurrencyField:
    """Exact currency-bearing source token consumed by a selected helper recipe."""

    output_reference: str
    source_file: str
    field_name: str
    token: str
    source_path: str
    source_sha256: str
    segment_type: str
    convention_id: str
    quote_ids: tuple[str, ...]
    dependency_reference: str
    token_kind: str

    def __post_init__(self) -> None:
        if (not self.output_reference.startswith("Yield/")
                or self.source_file not in {"curveConfigFile", "conventionsFile"}
                or not self.field_name or not self.token or not self.source_path
                or len(self.source_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.source_sha256)
                or not self.segment_type or not self.convention_id or not self.quote_ids
                or len(self.dependency_reference.split("/")) != 3
                or self.dependency_reference.split("/", 1)[0] != "Yield"
                or len(self.dependency_reference.split("/")[1]) != 3
                or not self.dependency_reference.split("/")[1].isalpha()
                or self.token_kind not in {"currency", "index", "curve-reference"}):
            raise ValueError("CCS helper currency field provenance is incomplete")
        object.__setattr__(self, "quote_ids", tuple(self.quote_ids))


@dataclass(frozen=True, slots=True)
class SelectedHelperCurrencyUse:
    """Currency-bearing source values reached by instantiated selected helpers."""

    output_reference: str
    segment_type: str
    convention_id: str
    quote_ids: tuple[str, ...]
    source_file: str
    field_name: str
    token: str
    source_path: str
    source_sha256: str
    token_kind: str
    effective_currency: str

    def __post_init__(self) -> None:
        if (not self.output_reference.startswith("Yield/") or not self.segment_type
                or not self.convention_id or not self.quote_ids
                or self.source_file not in {"curveConfigFile", "conventionsFile"}
                or not self.field_name or not self.token or not self.source_path
                or len(self.source_sha256) != 64
                or self.token_kind not in {"currency", "index", "curve-reference"}
                or len(self.effective_currency) != 3
                or not self.effective_currency.isascii() or not self.effective_currency.isalpha()):
            raise ValueError("selected helper currency-use provenance is incomplete")
        object.__setattr__(self, "quote_ids", tuple(self.quote_ids))


def selected_helper_currency_fields(
    *, output_reference: str, curve_node, segment, convention, currency: str,
    curve_config_file: Path, conventions_file: Path, segment_type: str,
    convention_id: str, quote_ids: tuple[str, ...],
    field_map: tuple[tuple[str, str, str, str, str], ...],
) -> tuple[CcsYieldCurrencyField, ...]:
    """Capture only helper fields passed into the selected source-built recipe.

    Each field-map tuple is (source-file, owner, field-name, raw-token, dependency ref).
    The selected nodes are checked against the parsed raw documents before they
    are recorded, so this metadata cannot be fabricated from curve identifiers.
    """
    config_bytes = Path(curve_config_file).read_bytes()
    conventions_bytes = Path(conventions_file).read_bytes()
    config_hash = sha256(config_bytes).hexdigest()
    conventions_hash = sha256(conventions_bytes).hexdigest()
    currency_fields = [item for item in field_map
                       if item[:3] == ("curveConfigFile", "curve", "Currency")]
    if len(currency_fields) != 1 or currency_fields[0][3].strip().upper() != currency:
        raise ValueError("selected helper currency differs from its source YieldCurve")
    result = []
    for source_file, owner_name, field_name, token, dependency in field_map:
        if owner_name not in {"curve", "segment", "convention"}:
            raise ValueError("unsupported CCS helper source owner")
        owner = {"curve": curve_node, "segment": segment,
                 "convention": convention}[owner_name]
        if (owner_name == "convention") != (source_file == "conventionsFile"):
            raise ValueError("CCS helper source owner and file differ")
        if source_file not in {"curveConfigFile", "conventionsFile"}:
            raise ValueError("unsupported CCS helper currency source")
        nodes = owner.findall(f"./{field_name}")
        if len(nodes) != 1 or (nodes[0].text or "").strip() != token:
            raise ValueError(f"selected CCS helper source field is missing or ambiguous: {field_name}")
        curve_path = f"YieldCurves/YieldCurve[CurveId='{output_reference.rsplit('/', 1)[-1]}']"
        if owner_name == "curve":
            path = f"{curve_path}/{field_name}"
        elif owner_name == "segment":
            path = (f"{curve_path}/{segment.tag}[Type='{segment_type}']"
                    f"/{field_name}")
        else:
            path = f"{convention.tag}[Id='{convention_id}']/{field_name}"
        kind = ("currency" if field_name == "Currency" else
                "index" if field_name in {"BMAIndex", "Index", "LiborIndex", "LongIndex", "ShortIndex"}
                else "curve-reference")
        result.append(CcsYieldCurrencyField(
            output_reference, source_file, field_name, token, path,
            config_hash if source_file == "curveConfigFile" else conventions_hash,
            segment_type, convention_id, quote_ids, dependency, kind))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class CcsYieldRecipe:
    curve: ql.YieldTermStructure
    pillars: tuple[HelperPillar, ...]
    cashflows: tuple[RateHelperCashflowGroup, ...] = ()
    helper_currency_fields: tuple[CcsYieldCurrencyField, ...] = ()
    selected_currency_uses: tuple[SelectedHelperCurrencyUse, ...] = ()

    def __post_init__(self) -> None:
        fields = tuple(self.helper_currency_fields)
        if any(not isinstance(item, CcsYieldCurrencyField) for item in fields):
            raise TypeError("CCS recipe helper currency fields must be source-bound records")
        object.__setattr__(self, "helper_currency_fields", fields)
        uses = tuple(self.selected_currency_uses)
        if any(not isinstance(item, SelectedHelperCurrencyUse) for item in uses):
            raise TypeError("CCS recipe selected currency uses must be source-bound records")
        object.__setattr__(self, "selected_currency_uses", uses)
