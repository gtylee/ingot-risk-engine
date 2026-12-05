"""Public LGM swaption pricing and calibration API."""
from __future__ import annotations

# Keep the original module's import surface while implementations live in
# focused pricing and calibration modules.
from datetime import date
from hashlib import sha256
from math import erfc, exp, isfinite, pi, sqrt

import numpy as np

from ingot.calibration.lgm.swaption import (
    DateDiscountCurve, bachelier_price, compile_instrument, compile_lgm_basket,
    normal_vol_from_price, source_curve_digest,
)
from ingot.calibration.lgm.types import (
    CalibrationResult, FixedSchedule, FloatingCoupon, LGMCalibrationSpec,
    SwaptionConvention, SwaptionInstrument, SwaptionPriceDiagnostics, SwaptionQuote,
)
from ingot.scenario_identity import canonical_day_counter
from ingot.simulation import LGM1F, LGMParams
from ingot.calibration.lgm.fit import calibrate_lgm
from ingot.calibration.lgm.pricing import (
    _price, _price_details, _validate_curve, price_swaption,
    price_swaption_diagnostics,
)

for _public_function in (calibrate_lgm, price_swaption, price_swaption_diagnostics):
    _public_function.__module__ = __name__


# Retain the historical module identities used by imports and serialized values.
for _value in (SwaptionQuote, SwaptionConvention, FixedSchedule, FloatingCoupon,
               SwaptionInstrument, SwaptionPriceDiagnostics, LGMCalibrationSpec,
               CalibrationResult):
    _value.__module__ = "ingot.calibration.types"
for _value in (DateDiscountCurve, bachelier_price, compile_instrument,
               compile_lgm_basket, normal_vol_from_price, source_curve_digest):
    _value.__module__ = "ingot.calibration.swaption"
