"""Typed projection of the report settings present in an ORE XML request."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


class OreReportRequestError(ValueError):
    """An ORE report selection cannot be represented safely."""


class OreOptionStatus(StrEnum):
    """Evidence class for one effective ORE option in a bounded request."""

    CONSUMED = "consumed"
    NATIVE_INERT = "native_inert"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class OreOptionContract:
    """Configured and effective value, with its request-scoped owner/status."""

    name: str
    configured_value: str | None
    effective_value: str
    default_value: str
    status: OreOptionStatus
    owner: str
    reason: str

    def __post_init__(self) -> None:
        if not self.name or not self.owner or not self.reason:
            raise OreReportRequestError("ORE option contract requires a name, owner, and evidence reason")


def parse_ore_boolean(value: str, field_name: str) -> bool:
    """Parse the pinned ORE boolean vocabulary without accepting new spellings."""
    if value in {"Y", "YES", "TRUE", "True", "true", "1"}:
        return True
    if value in {"N", "NO", "FALSE", "False", "false", "0"}:
        return False
    raise OreReportRequestError(f"{field_name} must use a pinned ORE boolean token")


def xva_exposure_profile_flags(parameters: Mapping[str, str]) -> tuple[bool, bool]:
    """Native netting/trade report selection; missing or empty preserves true."""
    net = parse_ore_boolean(parameters.get("exposureProfiles") or "Y", "XVA/exposureProfiles")
    trade = parse_ore_boolean(parameters.get("exposureProfilesByTrade") or "Y",
                              "XVA/exposureProfilesByTrade")
    return net, trade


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

    @property
    def setup_options(self) -> Mapping[str, OreOptionContract]:
        """Return the narrow, evidence-backed shared Setup/report contract.

        Only csvSeparator is consumed here. Other known active controls get an
        explicit unsupported disposition so they cannot look like parsed
        support. The set is deliberately small; it is not a census of ORE.
        """
        configured = self.setup_parameters.get("csvSeparator")
        separator = configured if configured is not None else ","
        if len(separator) != 1 or separator in {'"', "\\", "\r", "\n"}:
            raise OreReportRequestError("Setup/csvSeparator must be one CSV-safe character")
        options: dict[str, OreOptionContract] = {
            "csvSeparator": OreOptionContract(
                "csvSeparator", configured, separator, ",", OreOptionStatus.CONSUMED,
                "ordinary NPV/cashflow CSV writer",
                "native ORE passes Setup/csvSeparator to the report CSV format; the ordinary writer uses the effective character",
            )
        }
        na_string = self.setup_parameters.get("reportNaString")
        effective_na = na_string if na_string is not None else "#N/A"
        if not effective_na:
            raise OreReportRequestError("Setup/reportNaString cannot be empty")
        options["reportNaString"] = OreOptionContract(
            "reportNaString", na_string, effective_na, "#N/A", OreOptionStatus.CONSUMED,
            "ordinary NPV/cashflow CSV writer",
            "native ReportWriter uses Setup/reportNaString for missing report values",
        )
        comment = self.setup_parameters.get("csvCommentReportHeader")
        if comment is not None:
            status = OreOptionStatus.NATIVE_INERT if comment == "#" else OreOptionStatus.UNSUPPORTED
            options["csvCommentReportHeader"] = OreOptionContract(
                "csvCommentReportHeader", comment, comment, "#", status,
                "native CSV report header formatting",
                ("configured value matches the pinned native default"
                 if status is OreOptionStatus.NATIVE_INERT else
                 "custom native header comment formatting is not implemented by the selected Ingot report route"),
            )
        return MappingProxyType(options)

    @property
    def csv_separator(self) -> str:
        return self.setup_options["csvSeparator"].effective_value

    @property
    def report_na_string(self) -> str:
        return self.setup_options["reportNaString"].effective_value

    def option_contract(self, analytic_name: str, option_name: str) -> OreOptionContract:
        """Resolve a bounded analytic option where a native inert control is proved."""
        analytic = self.by_name.get(analytic_name)
        configured = analytic.parameter(option_name) if analytic is not None else None
        if analytic_name == "sensitivity" and option_name == "outputJacobi":
            value = parse_ore_boolean(configured or "N", "sensitivity outputJacobi")
            par = parse_ore_boolean(analytic.parameter("parSensitivity", "N") or "N",
                                    "sensitivity parSensitivity")
            inert = not par and value
            if not inert:
                raise OreReportRequestError(
                    "no shared report contract for sensitivity.outputJacobi when parSensitivity is enabled")
            return OreOptionContract(
                f"{analytic_name}.{option_name}", configured, "Y", "N",
                OreOptionStatus.NATIVE_INERT,
                "sensitivity report plan",
                "pinned native PricingAnalytic does not emit Jacobians when parSensitivity is off",
            )
        raise OreReportRequestError(f"no evidence-backed contract for {analytic_name}.{option_name}")
