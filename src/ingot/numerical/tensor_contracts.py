"""Backend and result identities shared by NumPy and optional torch execution."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ingot.domain.risk_objective import RiskAxis, RiskObjective


@dataclass(frozen=True, slots=True)
class BackendIdentity:
    name: str
    device: str
    dtype: str = "float64"

    def __post_init__(self) -> None:
        if self.name not in {"numpy", "torch"}:
            raise ValueError("backend name must be numpy or torch")
        if self.dtype != "float64":
            raise ValueError("the numerical foundation supports float64 only")
        if self.name == "numpy" and self.device != "cpu":
            raise ValueError("NumPy backend device must be cpu")
        if self.name == "torch" and self.device != "cpu" and not (
                isinstance(self.device, str) and self.device.startswith("cuda:") and self.device[5:].isdigit()
                and str(int(self.device[5:])) == self.device[5:]):
            raise ValueError("torch backend device must be cpu or explicit cuda:<index>")


@dataclass(frozen=True, slots=True)
class GradientResult:
    """First derivative values in the exact declared risk-axis order."""

    objective: RiskObjective
    axis: RiskAxis
    backend: BackendIdentity
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.objective, RiskObjective)
                or not isinstance(self.axis, RiskAxis)
                or not isinstance(self.backend, BackendIdentity)):
            raise ValueError("typed gradient identities required")
        values = tuple(float(value) for value in self.values)
        if len(values) != len(self.axis.definitions) or any(not isfinite(x) for x in values):
            raise ValueError("gradient values must be finite and match the risk axis")
        if self.objective.derivative_method != "pathwise":
            raise ValueError("this gradient result represents pathwise differentiation")
        if self.backend.name != "torch":
            raise ValueError("pathwise gradient results require the torch backend")
        object.__setattr__(self, "values", values)

    @property
    def axis_identity(self) -> str:
        return self.axis.identity

    @property
    def factor_keys(self):
        return self.axis.keys

    @property
    def units(self) -> tuple[str, ...]:
        """Derivative units, in order, as objective unit per factor unit."""
        return tuple(f"{self.objective.value_unit}/{item.unit}"
                     for item in self.axis.definitions)
