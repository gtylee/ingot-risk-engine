"""Typed projection of the report settings present in an ORE XML request."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


class OreReportRequestError(ValueError):
    """An ORE report selection cannot be represented safely."""


@dataclass(frozen=True, slots=True)
class OreAnalyticRequest:
    name: str
    active_flag: str | None
    parameters: Mapping[str, str]

    def __post_init__(self) -> None:
        parameters = dict(self.parameters)
        if (not self.name or any(not key for key in parameters)
                or len(parameters) != len(self.parameters)
                or (self.active_flag is not None and not self.active_flag)):
            raise OreReportRequestError("ORE analytic request has invalid identity or parameters")
        object.__setattr__(self, "parameters", MappingProxyType(parameters))

    @property
    def active(self) -> bool:
        if self.active_flag not in {"Y", "N"}:
            raise OreReportRequestError(f"{self.name} analytic has no active flag")
        return self.active_flag == "Y"

    def parameter(self, name: str, default: str | None = None) -> str | None:
        return self.parameters.get(name, default)

    def output_file(self, default: str) -> str:
        value = self.parameter("outputFileName", default)
        assert value is not None
        path = Path(value)
        if not value or path.is_absolute() or ".." in path.parts:
            raise OreReportRequestError(f"unsafe {self.name} output file name")
        return value


@dataclass(frozen=True, slots=True)
class OreReportRequest:
    analytics: tuple[OreAnalyticRequest, ...]
    setup_parameters: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        analytics = tuple(self.analytics)
        if (not analytics or any(not isinstance(item, OreAnalyticRequest) for item in analytics)
                or len({item.name for item in analytics}) != len(analytics)):
            raise OreReportRequestError("ORE report request requires unique typed analytics")
        object.__setattr__(self, "analytics", analytics)
        setup_parameters = dict(self.setup_parameters)
        if any(not key for key in setup_parameters):
            raise OreReportRequestError("ORE Setup has an empty parameter name")
        object.__setattr__(self, "setup_parameters", MappingProxyType(setup_parameters))

    @property
    def by_name(self) -> Mapping[str, OreAnalyticRequest]:
        return MappingProxyType({item.name: item for item in self.analytics})

    @property
    def active_by_name(self) -> Mapping[str, OreAnalyticRequest]:
        """Return configured active analytics, validating every active flag."""
        return MappingProxyType({item.name: item for item in self.analytics if item.active})

    @property
    def base_currency(self) -> str | None:
        setup_value = self.setup_parameters.get("baseCurrency", "").strip()
        if setup_value:
            return setup_value.upper()
        npv = self.by_name.get("npv")
        value = npv.parameter("baseCurrency") if npv is not None else None
        return value.strip().upper() if value and value.strip() else None

    @property
    def include_past_cashflows(self) -> bool:
        """Return the one explicitly supported cashflow-history selector."""
        cashflow = self.active_by_name.get("cashflow")
        if cashflow is None:
            return False
        token = (cashflow.parameter("includePastCashflows", "N") or "N").strip()
        if token not in {"N", "Y"}:
            raise OreReportRequestError("cashflow includePastCashflows must be Y or N")
        return token == "Y"
