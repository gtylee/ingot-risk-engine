# MinimalSetup EURGBP FX calibration inputs

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

The pinned FX market adapter resolves one observed EURGBP 1Y ATM Black vol
(`0.129775`) as a constant surface and independently prices the six configured
GBPEUR option targets. The targets are Black premiums in EUR per GBP with
unadjusted option expiries. Their volatility expiry uses the selected EUR
ACT/360 curve time; their ATMF strikes use dated EUR/GBP discount factors.
The original FX helper uses the EUR numerical time on both curves, so its
internal forward differs slightly from the dated forward.

`fit_gaussian_fx_calibration` is the reusable domestic-bank-account Gaussian
fit. It accepts explicit option targets, model clock, correlation, source
hashes, and domestic/foreign curve digests, then independently reprices the
discount and forward. The MinimalSetup adapter builds those inputs from the
source quote set. Separately, `calibrate_minimal_setup_joint` fits the pinned
source EUR/GBP LGM and GBPEUR FX calibration inputs using the joint
CrossCcyLGM kernel. These are distinct model scopes and their outputs are not
interchangeable.

The source XML declares seven sigma knots and eight initial values, but
`FxBsBuilder` uses the six option expiries as six bootstrap buckets
(`fxbsbuilder.cpp`, lines 116–120). The joint adapter binds the dated source
curves, forward targets, currency orientation, source simulation clock and
correlation to those six expiries. The generic Gaussian adapter instead
records its chosen tail policy explicitly and rejects curve or clock
mismatches.

No recorded report output is an input to either calculation. The original
native ORE executable has not been run as part of this bounded calibration
work, so the Python checks do not claim native output parity.
