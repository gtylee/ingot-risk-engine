"""Small first-order pathwise differentiation entry point."""
from __future__ import annotations

from collections.abc import Sequence

from ingot.domain.risk_objective import RiskAxis, RiskObjective
from ingot.numerical.backend import BackendContractError, NumericalBackend
from ingot.numerical.tensor_contracts import GradientResult


class DisconnectedGradientError(ValueError):
    """A requested risk input is not connected to the objective graph."""


def differentiate_scalar(value, leaves: Sequence, *, objective: RiskObjective,
                         axis: RiskAxis, backend: NumericalBackend) -> GradientResult:
    """Differentiate a scalar objective against ordered scalar risk leaves.

    The input leaf stays attached to its graph. Only the completed first-order
    gradient is materialized as Python float64 values in ``GradientResult``.
    """
    if backend.identity.name != "torch":
        raise BackendContractError("pathwise differentiation requires torch")
    if not isinstance(objective, RiskObjective) or not isinstance(axis, RiskAxis):
        raise BackendContractError("typed risk objective and axis are required")
    if objective.derivative_method != "pathwise":
        raise BackendContractError("objective derivative_method must be pathwise")
    if objective.market_treatment != "frozen_market":
        raise BackendContractError(
            "pathwise tensor differentiation currently requires frozen_market inputs"
        )
    leaves = tuple(leaves)
    if len(leaves) != len(axis.definitions):
        raise BackendContractError("risk-axis length must match the ordered input leaves")
    if len({id(leaf) for leaf in leaves}) != len(leaves):
        raise BackendContractError("each risk-axis entry must have a distinct input leaf")
    backend.validate(value)
    if value.ndim != 0:
        raise BackendContractError("pathwise differentiation requires a scalar objective")
    if not value.requires_grad:
        raise DisconnectedGradientError(
            f"objective {objective.name!r} has no gradient graph for risk axis {axis.identity!r}"
        )
    for leaf in leaves:
        backend.validate(leaf, requires_grad=True)
        if leaf.ndim != 0 or not leaf.is_leaf:
            raise BackendContractError("each risk-axis input must be a scalar leaf tensor")
    # Distinct Python tensor objects can still alias the same underlying
    # scalar (e.g. x.detach().requires_grad_()). Two physical factors must
    # never represent one storage location or report false independent risk.
    addresses = {(str(leaf.device), leaf.data_ptr()) for leaf in leaves}
    if len(addresses) != len(leaves):
        raise BackendContractError("distinct physical risk leaves cannot alias storage")

    import torch

    gradients = torch.autograd.grad(value.reshape(()), leaves, allow_unused=True,
                                    retain_graph=False, create_graph=False)
    if any(gradient is None for gradient in gradients):
        missing = tuple(axis.keys[i] for i, gradient in enumerate(gradients)
                        if gradient is None)
        raise DisconnectedGradientError(
            f"risk factors {missing!r} on axis {axis.identity!r} are disconnected "
            f"from objective {objective.name!r}"
        )
    values = tuple(float(gradient.detach().cpu().reshape(()).item())
                   for gradient in gradients)
    return GradientResult(objective, axis, backend.identity, values)
