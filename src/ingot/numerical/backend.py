"""Explicit float64 NumPy/Torch operations; optional Torch is loaded lazily."""
from __future__ import annotations

from dataclasses import dataclass
from math import erfc
from typing import Any, Sequence

import numpy as np

from ingot.numerical.tensor_contracts import BackendIdentity


class BackendUnavailableError(RuntimeError):
    """The requested optional backend or device is unavailable."""


class BackendContractError(ValueError):
    """An array violates the dtype, device, finiteness or gradient contract."""


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise BackendUnavailableError(
            "PyTorch is optional; install INGOT's aad extra to use this backend"
        ) from exc
    return torch


def _contains_torch_tensor(value) -> bool:
    if type(value).__module__.split(".")[0] == "torch":
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_torch_tensor(item) for item in value)
    return False


@dataclass(frozen=True, slots=True)
class NumericalBackend:
    """One explicit float64 CPU or CUDA backend; never falls back implicitly."""

    identity: BackendIdentity

    def __post_init__(self) -> None:
        if not isinstance(self.identity, BackendIdentity):
            raise BackendContractError("typed backend identity required")
        if self.identity.name == "torch":
            module = _torch()
            if self.identity.device.startswith("cuda:"):
                index = int(self.identity.device.split(":")[1])
                if not module.cuda.is_available() or index >= module.cuda.device_count():
                    raise BackendUnavailableError("requested torch CUDA device is unavailable")

    @classmethod
    def numpy(cls) -> "NumericalBackend":
        return cls(BackendIdentity("numpy", "cpu"))

    @classmethod
    def torch(cls, device: str = "cpu") -> "NumericalBackend":
        if device == "mps":
            raise BackendContractError("torch MPS does not support required float64")
        if device == "cuda":
            module = _torch()
            if not module.cuda.is_available():
                raise BackendUnavailableError("torch CUDA was requested but is unavailable")
            device = f"cuda:{module.cuda.current_device()}"
        if device != "cpu" and not (
            isinstance(device, str) and device.startswith("cuda:")
            and device[5:].isdigit() and str(int(device[5:])) == device[5:]
        ):
            raise BackendContractError("torch device must be cpu, cuda or cuda:<index>")
        return cls(BackendIdentity("torch", device))

    def array(self, values: Any, *, requires_grad: bool = False):
        """Construct constants or preserve an existing array/graph exactly."""
        if type(requires_grad) is not bool:
            raise BackendContractError("requires_grad must be boolean")
        if self.identity.name == "numpy":
            if requires_grad:
                raise BackendContractError("NumPy arrays cannot require gradients")
            if isinstance(values, np.ndarray):
                self.validate(values)
                return values
            if _contains_torch_tensor(values):
                raise BackendContractError("cannot convert a torch graph to NumPy")
            result = np.asarray(values, dtype=np.float64)
        else:
            module = _torch()
            if isinstance(values, module.Tensor):
                self.validate(values, requires_grad=requires_grad)
                return values
            if _contains_torch_tensor(values):
                raise BackendContractError("nested torch graphs require stack, not array conversion")
            # Existing float arrays must not undergo silent dtype changes.
            if isinstance(values, np.ndarray) and values.dtype != np.float64:
                raise BackendContractError("input arrays must be float64")
            result = module.tensor(values, dtype=module.float64, device=self.identity.device,
                                   requires_grad=requires_grad)
        self.validate(result, requires_grad=requires_grad)
        return result

    def validate(self, value: Any, *, requires_grad: bool = False) -> None:
        if self.identity.name == "numpy":
            if not isinstance(value, np.ndarray) or value.dtype != np.float64:
                raise BackendContractError("NumPy values must be float64 ndarrays")
            if requires_grad:
                raise BackendContractError("NumPy arrays cannot require gradients")
            if not np.isfinite(value).all():
                raise BackendContractError("NumPy values must be finite")
        else:
            module = _torch()
            if not isinstance(value, module.Tensor) or value.dtype != module.float64:
                raise BackendContractError("torch values must be float64 tensors")
            if str(value.device) != self.identity.device:
                raise BackendContractError("torch tensor device differs from backend identity")
            if requires_grad and not value.requires_grad:
                raise BackendContractError("requested torch input must require gradients")
            if not bool(module.isfinite(value).all().item()):
                raise BackendContractError("torch values must be finite")

    def stack(self, values: Sequence):
        values = tuple(values)
        for value in values:
            self.validate(value)
        result = np.stack(values) if self.identity.name == "numpy" else _torch().stack(values)
        self.validate(result)
        return result

    def concatenate(self, values: Sequence):
        values = tuple(values)
        for value in values:
            self.validate(value)
        result = (np.concatenate(values) if self.identity.name == "numpy"
                  else _torch().cat(values))
        self.validate(result)
        return result

    def gather(self, values, indices: Sequence[int]):
        """Gather a static, prevalidated coordinate map without graph conversion."""
        self.validate(values)
        indices = tuple(indices)
        if any(type(i) is not int or i < 0 or i >= len(values) for i in indices):
            raise BackendContractError("gather indices must be in the resolved array bounds")
        if self.identity.name == "numpy":
            return values[np.asarray(indices, dtype=np.int64)]
        return values[_torch().tensor(indices, device=self.identity.device, dtype=_torch().long)]

    def exp(self, values):
        self.validate(values)
        result = np.asarray(np.exp(values)) if self.identity.name == "numpy" else _torch().exp(values)
        self.validate(result)
        return result

    def log(self, values):
        self.validate_positive(values)
        result = np.asarray(np.log(values)) if self.identity.name == "numpy" else _torch().log(values)
        self.validate(result)
        return result

    def log1p(self, values):
        self.validate(values)
        self.validate_positive(values + 1.0)
        result = np.asarray(np.log1p(values)) if self.identity.name == "numpy" else _torch().log1p(values)
        self.validate(result)
        return result

    def erfc(self, values):
        self.validate(values)
        if self.identity.name == "numpy":
            result = np.fromiter((erfc(float(x)) for x in values.flat), dtype=np.float64,
                                 count=values.size).reshape(values.shape)
        else:
            result = _torch().special.erfc(values)
        self.validate(result)
        return result

    def where(self, mask, left, right):
        self.validate(left)
        self.validate(right)
        if self.identity.name == "numpy":
            if not isinstance(mask, (np.ndarray, np.bool_)) or mask.dtype != np.bool_:
                raise BackendContractError("where requires a NumPy boolean mask")
            result = np.where(mask, left, right)
        else:
            module = _torch()
            if (not isinstance(mask, module.Tensor) or mask.dtype != module.bool
                    or str(mask.device) != self.identity.device):
                raise BackendContractError("where requires a boolean mask on the backend device")
            result = module.where(mask, left, right)
        self.validate(result)
        return result

    def validate_nonnegative(self, values) -> None:
        self.validate(values)
        nonnegative = (bool(np.all(values >= 0)) if self.identity.name == "numpy"
                       else bool((values >= 0).all().item()))
        if not nonnegative:
            raise BackendContractError("expected finite nonnegative values")

    def validate_positive(self, values) -> None:
        self.validate(values)
        positive = (bool(np.all(values > 0)) if self.identity.name == "numpy"
                    else bool((values > 0).all().item()))
        if not positive:
            raise BackendContractError("discount factors must be positive")

    def sum(self, values):
        self.validate(values)
        result = np.asarray(np.sum(values)) if self.identity.name == "numpy" else values.sum()
        self.validate(result)
        return result

    def sum_axis(self, values, axis: int):
        self.validate(values)
        if type(axis) is not int or not 0 <= axis < values.ndim:
            raise BackendContractError("sum axis must be an actual array dimension")
        result = (np.asarray(np.sum(values, axis=axis)) if self.identity.name == "numpy"
                  else values.sum(dim=axis))
        self.validate(result)
        return result

    def materialize(self, values) -> tuple[float, ...]:
        """Explicit result boundary, never used in a pricing graph."""
        self.validate(values)
        if self.identity.name == "numpy":
            return tuple(float(x) for x in values.reshape(-1))
        return tuple(float(x) for x in values.detach().cpu().reshape(-1).tolist())
