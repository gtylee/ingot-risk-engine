"""Internal simulation XML reader helpers."""
from __future__ import annotations

from ingot.ore_definitions.types import Parameters, CrossAssetModel, MarketDefinition, ExecutionCapability


def _execution_capability(parameters: Parameters | None,
                          model: CrossAssetModel | None,
                          market: MarketDefinition | None) -> ExecutionCapability:
    reasons: list[str] = [
        "simulation.xml definitions are not connected to an end-to-end scenario execution adapter"
    ]
    if parameters is None:
        reasons.append(
            "Simulation/Parameters is absent; the XML has no scenario date grid or process settings"
        )
    else:
        if parameters.date_grid is None:
            reasons.append("a valuation date is required before the Parameters grid can be resolved")
        if parameters.sequence in {"MersenneTwister", "MersenneTwisterAntithetic"}:
            reasons.append(
                f"ORE {parameters.sequence} has no verified parity mapping to NumPy MT19937 "
                "and is not mapped"
            )
        elif parameters.sequence in {
            "Sobol", "SobolBrownianBridge", "SobolBrownianGenerator",
            "Burley2020SobolBrownianBridge",
        }:
            reasons.append(
                f"ORE {parameters.sequence} has no verified NumPy parity mapping and is not mapped"
            )
        if parameters.discretization == "Euler":
            reasons.append(
                "Euler discretization is parsed but not implemented by the current LGM transition kernel"
            )
        if parameters.time_steps_per_year:
            reasons.append("TimeStepsPerYear is parsed but is not wired into XML scenario execution")
        if parameters.close_out_lag is not None:
            reasons.append(
                "CloseOutLag is parsed as a separate calendar schedule; MPOR execution is not implemented"
            )
        if parameters.mpor_mode == "StickyDate":
            reasons.append(
                "MporMode StickyDate is preserved but sticky-date MPOR execution is not implemented"
            )

    if model is None:
        reasons.append("Simulation/CrossAssetModel is absent; no model specification is available")
    else:
        if not model.interest_rate_models and not model.unsupported_model_sections:
            reasons.append("CrossAssetModel has no supported interest-rate model definitions")
        reasons.extend(
            f"model section {section} is parsed as present but is not supported by the current scenario kernel"
            for section in model.unsupported_model_sections
        )
        for resolution in model.resolved_interest_rate_models.values():
            spec = resolution.model
            if spec.volatility.calibrate or spec.reversion.calibrate:
                reasons.append(
                    f"LGM calibration is requested for {resolution.currency}; the starting values are parsed, "
                    "but calibration is not validated or performed"
                )
            if spec.shift_horizon != 0.0:
                reasons.append(
                    f"LGM ShiftHorizon={spec.shift_horizon:g} for {resolution.currency} "
                    "is parsed but not implemented"
                )
        if model.measure not in {"", "LGM"}:
            reasons.append(
                f"CrossAssetModel Measure {model.measure!r} is not supported by the current scenario kernel"
            )
        if model.discretization == "Euler":
            reasons.append(
                "Euler discretization is parsed but not implemented by the current LGM transition kernel"
            )
    if market is None:
        reasons.append("Simulation/Market is absent; scenario market coordinates are unavailable")
    # Stable order and no duplicate blockers (e.g. Euler in both sections).
    return ExecutionCapability(
        can_execute_simulation_xml=False,
        reasons=tuple(dict.fromkeys(reasons)),
    )
