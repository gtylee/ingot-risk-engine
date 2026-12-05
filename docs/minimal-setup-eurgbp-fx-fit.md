# MinimalSetup EURGBP FX Gaussian fit

The pinned FX market adapter resolves one observed EURGBP 1Y ATM Black vol
(`0.129775`) as a constant surface and independently prices the six configured
GBPEUR option targets. The targets are Black premiums in EUR per GBP with
unadjusted option expiries. Their volatility expiry uses the selected EUR
ACT/360 curve time; their ATMF strikes use dated EUR/GBP discount factors.
The original FX helper uses the EUR numerical time on both curves, so its
internal forward differs slightly from the dated forward.

`fit_minimal_eurgbp_fx_sigma` consumes successful source-bound EUR and GBP
INGOT LGM fits. It uses the domestic-bank-account transition covariance for
`J_EUR - J_GBP + Z_FX`, and evaluates the discounted option expectation by
joint Gaussian exponential tilting. This reproduces both the dated EUR
discount and the converted GBP forward to `1e-10` without treating the raw
FX spot distribution as a risk-neutral forward. The source correlation is
`rho(EUR,GBP)=0.3`; both rate/FX correlations are zero. A non-PSD correlation
matrix is rejected by the transition kernel.

There are six priced options but the source ORE sigma grid declares seven
knots and eight values. The INGOT fit therefore declares its own identifiable
parameterization: one nonnegative sigma for each interval ending at a quoted
expiry, with a flat final tail. It does not claim to recover ORE's eight
sigma parameters. On the original source premiums, using separately fitted
EUR and GBP rates, the six sigmas are approximately `0.1302039424,
0.1297360326, 0.1293376493, 0.1289309929, 0.1285023050,
0.1270282372`. Maximum absolute unit-premium residual is `2.78e-16`,
maximum domestic discount error `1.12e-16`, and maximum converted-forward
error `2.23e-16`. Independent high-order integration checks the Gaussian
FX log-variance, and a three-bucket synthetic case recovers its sigmas.

This is an INGOT domestic-measure Gaussian fit. The two LGM rate fits use an
explicit ACT/365F model clock and INGOT conditional coupons; ORE has its own
LGM calibration clock and proRata floating-spread mapping. The observed FX
premium's EUR ACT/360 time is retained separately. No ORE native cross-asset
calibration or pathwise parity is claimed.
