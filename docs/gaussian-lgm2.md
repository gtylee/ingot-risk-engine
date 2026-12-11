# Calibrated two-factor Gaussian LGM for swap XVA

A single rate factor makes every maturity move together according to one
loading. A second, faster mean-reverting factor lets the curve steepen and
flatten independently. The new native model is a scoped research engine for
single-currency fixed/indexed-term swaps, static uncollateralized
CVA/DVA/PFE. It does not silently replace the one-factor ORE-compatible engine.

## Model and volatility curves

The two independently specified volatility schedules are piecewise constant
**short-rate/OU** volatilities, not LGM alphas. With constant mean reversions
a₁ < a₂, instantaneous correlation ρ, and short-rate volatility functions
σ₁(t), σ₂(t):

$$
H_i(t)=\frac{1-e^{-a_i t}}{a_i},\qquad H_i(t)=t\text{ if }a_i=0,
\qquad dX_i(t)=\sigma_i(t)e^{a_i t}\,dW_i^{LGM}(t).
$$

The covariance clock is

$$
Z_{ij}(t)=\rho_{ij}\int_0^t \sigma_i(u)\sigma_j(u)e^{(a_i+a_j)u}\,du.
$$

Every exact simulation step integrates the intersection of the two volatility
schedules, including the off-diagonal covariance. No Euler stepping or
fitted diagonal jitter is used. X is a two-vector of martingale coordinates
under the LGM measure, **not** the mean-reverting money-market OU state.
Both factors are preserved. The common scenario output's single rate-state
array is merely the instantaneous stochastic short-rate projection; it is
insufficient to value a two-factor bond.

For a selected initial discount curve P₀,

$$
P(t,T)=\frac{P_0(T)}{P_0(t)}\exp\left[-(H_T-H_t)^T X_t
-\tfrac12(H_T^T Z_t H_T-H_t^T Z_t H_t)\right],
$$

$$
N(t)=\frac{\exp(H_t^T X_t+\tfrac12H_t^T Z_t H_t)}{P_0(t)}.
$$

Gaussian exponential moments give E[1/N(t)]=P₀(t) and
E[P(t,T)/N(t)]=P₀(T). The model nests constant short-rate volatility
G2++ economics in these LGM coordinates. Native QuantLib G2 conditional bonds
(with the explicit OU-coordinate transformation), bond options and three
simple physical swaptions independently verify this limit; the zero-second-vol
limit agrees with native Hull–White. ORE C++ has not been claimed to
implement this particular two-factor XVA route.

## Calibration and coupon valuation

The existing source instrument compiler supplies fixed and floating payment
schedules, index fixing/value/maturity dates, coupon and index day counts,
normal-volatility premiums, separate projection and discount curves, and
source quote/curve fingerprints. The model prices physical term swaptions
by integrating the exponential cashflow expressions under the expiry-forward
Gaussian distribution with mean −Z(t)H(t) and covariance Z(t).
For a floating payment at Tₚ with index value and maturity dates Tᵥ,Tₘ,
the payment-forward expected future fixing includes the multiplier

$$
C=\exp\left((H_m-H_v)^\top\left[Z(f)-Z(t)\right](H_m-H_p)\right),
$$

where f is the contractual fixing date. The deterministic projection basis
uses the exact initial projection discount ratio. Conditional upon one
Gaussian factor, the exercise intervals are located by sampling/bracketing
roots; truncated exponential Gaussian moments are integrated analytically.
The other factor uses Gaussian quadrature, with a finer boundary grid and
doubled order checked after fitting. This is not a formal global root-count
certificate for arbitrary exotic payoffs.

The same correction is the default **model_consistent_term** native XVA
coupon mode. An index fixing is frozen on its actual event; no correction is
added after observation. **market_curve** explicitly selects the existing
moved-market discount-ratio pricing for comparison with ordinary ORE
deterministic prices. They can differ for off-index-maturity payment dates.
The old one-factor API is unchanged.

Calibrated parameters retain a receipt that checks the actual curve
definitions at XVA entry. Training uses ATM normal-volatility residuals in
bp from unit-notional swaption premiums. The optimiser uses log-volatility
parameters and a first-difference penalty between adjacent log buckets.
Fixed mean reversions and correlation are **not** estimated by this fit.
Data-only Jacobian rank is checked separately from regularisation. Solver
success means numerical convergence and accepted quadrature error, not
that every instrument is well fitted. Inspect the errors and holdout.

Install SciPy separately (pip install 'scipy>=1.10') to use its established
least-squares solver for calibration. Simulation and analytical pricing are
NumPy/QuantLib only, without a SciPy import requirement for manual models.

## Source case: historical ORE quote basket and three actual swaps

The fixture reconstructs raw 5 February 2016 ORE EUR OIS and EURIBOR-6M curve
inputs and source swaption normal-volatility quotes from the pinned
ore_mpor_predecessor/Examples/Input, with the three original contractual
swaps from multi_swap/Input. Both native ORE and INGOT explicitly reconfigure
the legacy XML to indexed coupons for **curves and trades**; the original
at-par defaults are not the same experiment. This is a source-input
convention change, not a fitted adjustment. Fresh, independent native ORE
matches all 46 selected calibration pillars at eight-decimal discount-factor
reporting precision and all three initial **market-curve** NPVs at six decimals.

Nine ATM normal quotes (1Y, 3Y, 5Y expiries × 2Y, 5Y, 10Y tenors) fit three
independent volatility buckets per factor. Mean reversions 0.01 and 0.25
and correlation −0.95 are fixed shape assumptions selected in initial
exploratory work, not uniquely identified by this basket. Six 3Y/4Y-tenor
quotes were absent from the initial exploration and subsequent fit. This
is cross-sectional holdout evidence, not prospective market performance.

| Model | Fitted volatility parameters | Maximum training error | Maximum holdout error |
|---|---:|---:|---:|
| 1 factor | 3 (rank 3) | 17.6222 bp | 11.2014 bp |
| 2 factors | 6 (rank 6) | 1.2907 bp | 1.3003 bp |

Two-factor annualised short-rate volatilities:
σ₁ = (0.011994, 0.008792, 0.008538);
σ₂ = (0.014459, 0.004878, 0.002662).
Knots are actual 1Y and 3Y expiry year fractions (1.00548 and 3.00274);
final buckets extend beyond the last quote. The 1F baseline has the same
training quotes, curves, fixed slow-factor mean reversion and three fitted
volatility buckets, with second factor exactly zero.

Same three swaps, seed 42, 81 exact-event dates, one legal net, identical
illustrative static credit (2% counterparty, 1.2% own hazard, 40% recovery),
**model-consistent** coupon pricing:

| Paths | 1F CVA, EUR | 2F CVA, EUR | 1F DVA, EUR | 2F DVA, EUR | 1F peak 99% PFE | 2F peak 99% PFE |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 10.27 | 1.23 | 23,025.92 | 23,023.65 | 48,773 | 0 |
| 2,048 | 20.93 | 5.32 | 23,031.41 | 23,023.07 | 54,617 | 12,689 |
| 8,192 | 23.98 | 6.64 | 23,034.56 | 23,023.73 | 57,393 | 16,500 |
| 32,768 | 23.63 | 6.94 | 23,035.36 | 23,024.44 | 59,094 | 17,840 |

The deeply negative starting net makes positive exposure a rare tail:
2,048 paths do **not** resolve that CVA/PFE accurately. At 32,768 paths
2F peak PFE is roughly 70% lower on this particular book, not a general
conclusion. DVA is nearly unchanged. The three-trade, 81-event 2,048-path
run takes about 0.15 seconds per model on the development machine, excluding
calibration. The independent discounted **paid plus unpaid** value
martingale is checked for each trade on 32,768 paths including five off-index
payment periods; ex-payment marks alone are not cum-dividend value.

## API and scope

Import calibrate_gaussian_lgm2 from ingot.calibration.gaussian_lgm2
and GaussianLgm2XvaRequest, run_gaussian_lgm2_xva from
ingot.native_gaussian_lgm2. Supply the compiled ATM swaptions, explicit
discount and projection curve views, and initial GaussianLgm2Parameters
to calibrate_gaussian_lgm2. The resulting calibration receipt is the model
argument to GaussianLgm2XvaRequest, together with the typed context,
portfolio, market, market_configuration, scenario, and credit.

The projection role may be shared by several named index aliases, but
multiple separate projection curves are not assumed covered by a single
fit. Single-currency model; no new multi-currency, CSA/MPOR, AAD, exercise
or SIMM support, and no full stochastic ORE parity claim. A manual
model can use moved-market simple compounded O/N coupons only via an explicit
market_curve request; model-consistent O/N coupon valuation is not implied.


## Controlled one-factor null experiment

The executed [notebook 22](../notebooks/22_calibrated_two_factor_lgm_xva.ipynb)
also generates a fresh synthetic ATM quote basket from the known piecewise
one-factor model (slow volatilities 0.006, 0.009 and 0.0075). Both the
one-factor fit and an independently fitted two-dimensional nested-null
representation recover these volatilities to numerical precision, with
zero second-factor volatility. On 2,048 common Sobol paths their factor
states, signed marks, deflated marks, EPE/ENE/PFE, CVA and DVA are bitwise
identical. A perfect fit alone cannot uniquely identify unconstrained
two-factor dynamics: explicitly selecting the nested, zero-volatility
second factor is the economic model-selection decision.
