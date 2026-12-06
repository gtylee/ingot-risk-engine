"""ORE settings adapter for the generic Sobol Brownian bridge stream."""
from __future__ import annotations

from ingot.ore_definitions.types import Parameters
from ingot.simulation.sobol_bridge import SobolBridgeStream


def sobol_bridge_from_ore_parameters(parameters: Parameters, *,
                                     factor_order: tuple[str, ...],
                                     process_role: str) -> SobolBridgeStream:
    """Resolve the supported ORE process settings into a replayable QL stream."""
    if not isinstance(parameters, Parameters) or parameters.date_grid is None:
        raise ValueError("resolved ORE Parameters date grid is required")
    if parameters.sequence != "SobolBrownianBridge":
        raise ValueError("only ORE SobolBrownianBridge sequence is supported")
    if parameters.ordering != "Steps" or parameters.direction_integers != "JoeKuoD7":
        raise ValueError("unsupported ORE Sobol ordering or direction integers")
    if (parameters.close_out_lag is not None or parameters.mpor_mode != "ActualDate" or
            parameters.time_steps_per_year not in {None, 0}):
        raise ValueError("closeout or extra process time steps require a separate stream grid")
    if parameters.discretization not in {None, "Exact"}:
        raise ValueError("only the Exact process-grid stream contract is supported")
    grid = parameters.date_grid
    if grid.close_out_grid is not None:
        raise ValueError("closeout event grid is not a supported process grid")
    return SobolBridgeStream(parameters.seed, grid.model_times, tuple(factor_order),
        tuple(range(parameters.samples)), process_role)
