"""Bounded instrument wrappers over QuantLib."""

from .european_swaption import (EuropeanSwaptionSpec, Premium, SwaptionPrice,
                                UnderlyingSwap, price_european_swaption)
from .bermudan_swaption import (BermudanPrice, BermudanSwaptionSpec,
                                BermudanUnderlying, ExerciseFee, price_bermudan_swaption)
from .coterminal_residual import (CoterminalResidualPrice, CoterminalResidualSpec,
                                  ResidualExerciseSlice, price_coterminal_residual,
                                  residual_exercise_slices)

__all__ = ["EuropeanSwaptionSpec", "Premium", "SwaptionPrice",
           "UnderlyingSwap", "price_european_swaption"]
__all__ += ["BermudanPrice", "BermudanSwaptionSpec", "BermudanUnderlying",
            "ExerciseFee", "price_bermudan_swaption"]
__all__ += ["CoterminalResidualPrice", "CoterminalResidualSpec",
            "ResidualExerciseSlice", "price_coterminal_residual",
            "residual_exercise_slices"]
