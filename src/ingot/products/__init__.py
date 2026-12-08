"""Bounded instrument wrappers over QuantLib."""

from .capfloor import (CapFloorContract, CapFloorPrice, SuppliedCapFloorMarketRoles,
                       bachelier_optionlet_unit_value, capfloor_forward_from_bonds,
                       price_capfloor)
from .fra import fra_settlement_amount
from .fx_option import FxOptionContract

from .european_swaption import (EuropeanSwaptionSpec, Premium, SwaptionPrice,
                                UnderlyingSwap, price_european_swaption)
from .bermudan_swaption import (BermudanPrice, BermudanSwaptionSpec,
                                BermudanUnderlying, ExerciseFee, price_bermudan_swaption)
from .exercise_aware_swaption import (
    ExerciseAwareSwaptionPrice, ExercisedSwapMark, RemainingObligations,
    ResidualCashflow, mark_exercised_swaption, price_exercise_aware_swaption,
)
from .coterminal_residual import (CoterminalResidualPrice, CoterminalResidualSpec,
                                  ResidualExerciseSlice, price_coterminal_residual,
                                  residual_exercise_slices)

__all__ = ["EuropeanSwaptionSpec", "Premium", "SwaptionPrice",
           "UnderlyingSwap", "price_european_swaption"]
__all__ += ["CapFloorContract", "CapFloorPrice", "SuppliedCapFloorMarketRoles",
            "bachelier_optionlet_unit_value", "capfloor_forward_from_bonds",
            "price_capfloor", "fra_settlement_amount"]
__all__ += ["BermudanPrice", "BermudanSwaptionSpec", "BermudanUnderlying",
            "ExerciseFee", "price_bermudan_swaption"]
__all__ += ["ExerciseAwareSwaptionPrice", "RemainingObligations",
            "price_exercise_aware_swaption"]
__all__ += ["ExercisedSwapMark", "ResidualCashflow", "mark_exercised_swaption"]
__all__ += ["FxOptionContract"]
__all__ += ["CoterminalResidualPrice", "CoterminalResidualSpec",
            "ResidualExerciseSlice", "price_coterminal_residual",
            "residual_exercise_slices"]
