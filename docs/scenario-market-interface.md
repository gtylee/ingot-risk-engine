# Scenario-market interface (broader design)

**Historical design proposal.** This document defines intended boundaries and
illustrative interfaces from before later calibrated-market work. Its API names
and implementation gaps describe that earlier design, not the current engine.
Implemented calibrated IR/FX paths and original source observation-grid
adapters now exist for bounded configurations; not all proposed generic
scenario market behavior has been implemented. See
[current status](current-status.md) and [architecture](architecture.md).
PythonORE and native ORE remain references/oracles, not runtime dependencies.

## Source reference

The requested architectural reference pin is PythonORE `e2dff507c`, in
`pythonore/compute/lgm.py`, `pythonore/compute/lgm_calibration.py`, and
`pythonore/compute/lgm_fx_hybrid.py`. In particular, the reference separates
piecewise LGM parameters and simulation (`LGMParams`, `LGM1F`,
`simulate_lgm_measure`, `simulate_ba_measure`), currency calibration inputs and
results (`CurrencyLgmConfig`, `LgmCalibrationConfig`, `LgmMarketInputs`,
`LgmCalibrationResult`, `calibrate_lgm_currency`,
`calibrate_lgm_batch`), and the multi-currency IR/FX factor set
(`MultiCcyLgmParams`, `LgmFxHybrid`). These modules are architectural references
only; INGOT must implement its own types and behavior.

The read-only PythonORE checkout at `/private/tmp/pythonorerunner-input-only-fx`
is pinned to `e2dff507ce68d30a8f23aa067f4a7112270bf635`. It is a formula and
test reference only; native ORE remains the acceptance oracle.

## Data flow

The intended dependency direction is:

```text
ORE files -> parsed market/model specs -> BuiltMarket -> calibrated scenario model
                                               \                         /
                                                -> ScenarioMarketCube <-
                                                            |
                                          scenario valuation / exposure
```

File parsing ends before calibration or valuation. The valuation functions
receive typed values and an explicit valuation context; they do not receive file
paths, XML nodes, or mutable QuantLib handles. The deterministic `BuiltMarket`
is the common input to both ordinary valuation and future scenario generation.
Scenario generation creates new states; it never mutates `BuiltMarket`.

## Core types

The following are proposed contracts for the calibrated-model extension. The
implemented manual LGM and raw EUR path APIs are narrower and are described in
the runtime modules; they must not be treated as calibrated-model support.

### Context, grid, and provenance

- `ValuationContext`: `asof: date`, `base_currency: CurrencyCode`, and an
  explicit `PricingMeasure`. A future risk request can carry collateral or
  reporting currency separately; these concepts must not be inferred from the
  base currency.
- `ScenarioGrid`: a strictly increasing tuple of calendar dates with the
  valuation date identified explicitly. Model time coordinates must be derived
  using a named day counter and reference date, not treated as calendar dates.
- `MarketProvenance`: as-of date, selected market configuration, source quote
  identifiers and values (or stable hashes), curve/convention identifiers,
  calibration inputs, and validation diagnostics. It records where the built
  state came from without keeping paths open or reading reference outputs.

### Deterministic built market

`BuiltMarket` is an immutable, calibrated snapshot with the valuation date and
base currency, selected discount curves by currency, forwarding curves by
index, FX spots keyed by an oriented `(base_currency, quote_currency)` pair,
fixings, conventions, and `MarketProvenance`. Curve views expose explicit
calendar, day-count, interpolation, reference-date, and extrapolation semantics.
Quote orientation and spot-versus-settlement-date semantics are part of the
typed data. A valuation function may query curve views for factors; it must not
re-parse market files or infer a missing curve or FX orientation.

Conceptually, deterministic valuation becomes:

```text
price(context: ValuationContext, trades: tuple[Trade, ...], market: BuiltMarket)
    -> PricingResult
```

Contractual schedule generation remains independent of the deterministic or
scenario market state.

### Scenario specification and calibration

- `ScenarioModelSpec`: model choices and calibration controls parsed from
  supported inputs. It contains per-currency piecewise volatility/reversion
  parameter blocks, parameter transformations, calibration baskets, FX pairs
  and volatility inputs, and a fully labelled factor-correlation specification.
- `CalibratedScenarioModel`: immutable per-currency LGM parameters and any
  supported FX model parameters, with the exact factor ordering, selected
  measure, calibration reference date, and calibration results. Results include
  the calibration points and residuals/RMSE; a failed or unsupported
  calibration is explicit and cannot silently fall back to a proxy.
- `calibrate_scenario_model(context, market: BuiltMarket, spec:
  ScenarioModelSpec) -> CalibratedScenarioModel`: consumes the built market and
  typed spec only. It does not perform XML or filesystem access.

The calibrated model records its measure because LGM state interpretation and
discount-factor reconstruction depend on it. Parameter grids are expressed in
model time from a named reference date, with finite, ordered breakpoints and
validated values. INGOT's `LGMParams` bind calibrated values to both a model
reference date and a canonical day-counter name; simulation rejects a mismatch
with the scenario grid. Manually specified parameters remain explicitly marked
as manual, and their values/provenance are fingerprinted into the generated
paths. Day-counter aliases such as `Actual/360` and `ACT/360` normalize to the
same canonical clock without converting time coordinates.

The first raw EUR swap scenario slice projects floating coupons with the
contractual-accrual-period forward `((P(t,start)/P(t,end))-1)/accrual`. It does
not claim that an irregular accrual end is the standard EURIBOR-6M index
maturity. Compiled schedules retain that index maturity date, and output labels
the projection convention and any coupon periods where the dates differ.
Credit survival inputs also require non-empty source provenance and must match
the exposure profile's exact date grid and canonical clock. Fresh scenario
generation requires zero initial LGM states, normalized `P(0)=1` curves and
`N(0)=1` numeraires; FX inputs, when present, require an explicit positive `S0`.

### Scenario generation and cube

`ScenarioGenerator.generate(context, market, calibrated_model, grid,
path_count, rng) -> ScenarioMarketCube` takes an explicit random stream and
returns a cube with labelled date and path axes. The cube carries the context,
grid, measure, factor labels, calibration/market provenance, and generated
market states. `state_at(date_index, path_index)` returns an immutable
`ScenarioMarketState` containing:

- currency discount-curve views usable at every contractual payment date;
- index-forward views and fixing values usable at every accrual/fixing date;
- FX spots with explicit pair orientation; and
- valuation date, base currency, measure, and market/model provenance.

States must be sufficient for the same schedule/evaluation path used by
deterministic valuation. A cube containing only LGM factors or FX spots is not a
pricing market unless a separately specified adapter can reconstruct all
required curves and fixings without hidden state.

## FX carry and measure requirements

For the implemented deterministic-rate quote-currency FX slice, a spot
`S=domestic/foreign` carries exactly by `S(t)=S(0) P_foreign(0,t)/P_domestic(0,t)`
when volatility is zero. Each stochastic transition uses this discount-ratio
carry and integrates piecewise FX variance across every configured knot. The
supported FX forward path pricer takes the contractual `FXForward` and its
evaluated lifecycle result together; the latter supplies one adjusted settlement
date for both signed legs. Marks are domestic, ex-dividend and zero from
settlement onward; paid legs appear only on that date. Stochastic rate/FX
hybrids remain unsupported.
The raw GBP/USD acceptance fixture provides a third reporting currency and
separate GBP/USD curve clocks. Its evaluated FX factors establish USD per GBP
by their ratio, and its raw convention fixes the shared settlement date. Full
raw path valuation awaits an explicit common model-clock curve adapter; this
deterministic-rate kernel does not infer one from those unequal clocks.

FX dynamics must state which currency is the base and quote for each pair, the
pricing measure, and how its drift follows from the corresponding currency
curves and any collateral/numeraire choice. Carry is not an untyped scalar with
an implied convention.

PythonORE's current `LgmFxHybrid.simulate_paths` accepts `rd_minus_rf` from the
caller and uses it as a simplified log-spot drift. That convenience input is a
proxy, not INGOT's FX-carry contract. INGOT must require an explicit typed
`FxCarrySpec` (or a model implementation that derives carry under the selected
measure from `BuiltMarket`) and validate the inputs. If a supported measure and
carry cannot be constructed, scenario pricing fails closed. No silent use of
zero drift, a flat-rate shortcut, or an unspecified collateral curve is
allowed.

Factor labels and order are deterministic, for example `IR:EUR`, `IR:USD`,
`FX:EUR/USD`. Correlation inputs must be finite, symmetric, unit-diagonal, and
positive semidefinite within a documented numerical tolerance. Any permitted
regularization must be recorded in calibration provenance; material invalidity
must fail rather than be hidden by eigenvalue clipping.

## Boundaries and future acceptance

ORE adapters parse the raw inputs into `ScenarioModelSpec` and market snapshot
types. Market construction produces `BuiltMarket`; calibration and generation
consume it. Scenario valuation consumes a `ScenarioMarketState` through the
same contractual schedules and typed trade valuation interface. The comparator
remains an external validation tool and must run fresh native ORE and INGOT
processes on independent raw-only copies.

Before claiming the broader calibrated scenario-market or full XVA workflow,
acceptance must cover at least one
non-flat calibrated curve setup, model calibration residuals, deterministic
state reconstruction at selected dates, one IR-only scenario valuation, and
one cross-currency case with explicit FX carry. Each comparison must report
schemas, keys, all numeric fields, tolerances, and provenance. Until those cases
pass, the broader calibrated scenario-market and full XVA workflow remain
unaccepted. Existing narrow factor simulation, single-swap path valuation and
pure exposure kernels have their own implementation tests but no native
pathwise parity claim.

## Shared contract and first acceptance gate

Valuation carries explicit base currency, pricing measure, valuation date, model
clock reference date and day counter. Calendar dates and model times are distinct
coordinates; convert between them explicitly. The first point is valuation date
at model time zero. NumPy is a declared runtime dependency because the public
simulation API uses its arrays and random generators.

Simulation arrays use `[date, path]`; exposure marks use `[trade, path, date]`;
numeraires use `[path, date]`. An adapter validates date order, path count,
trade order and stable path identities before transposing. Currency and measure
labels travel with market values. Start with single-currency LGM under the
currency's domestic LGM numeraire. The numeraire is normalized to
`N(0)=1`; raw base-currency marks are divided by it exactly once. Deflated marks
remain in those units through exposure and CVA/DVA integration, without another
discount factor. Cross-currency dynamics require a separately validated
measure and FX drift derived from the chosen numeraire and rates.

Fixings are projected before fixing, taken from observed history on and after
the fixing date, and retained after fixing. As-of synthesis requires an
explicitly enabled rule. Paid coupons leave remaining value. Compile schedules
once and reuse them across deterministic and scenario valuation; scenario
market states supply payment-date discount factors and fixing-date forwards
without reopening files.

The next broader market-acceptance case is one uncollateralized EUR fixed/6M-floating swap,
non-flat discount and projection curves, and a grid containing every fixing and
payment date. First require zero-volatility curve reconstruction, then
nonzero single-currency LGM paths. Check time-zero NPV at the existing native
tolerance, exact schedules and fixing identities, `P(t,t)=1`, positive
normalized numeraires, coupon lifecycle and zero value after maturity. Compare
keyed path marks, numeraires, deflated marks and exposure rows to native only
after RNG order and grids align. Before then, report Monte Carlo error in
standard errors and grid bias separately; that is statistical evidence, not
pathwise parity. Finish with deterministic CVA/DVA from the accepted deflated
cube.

## Shared model clock over raw discount curves

`build_model_clock_discount_views` exposes each built currency discount curve on a
common ACT/365F simulation clock. The view retains its source curve, native
ACT/360 or ACT/365F clock, dated interpolation knots, source provenance, and
separate model-view identity. The transformation is exact for these two day
counters: a model time `t` maps to source time `365t/360` for ACT/360 and to
`t` for ACT/365F. Discount factors at source knot dates and off-knot dates are
unchanged. Observation dates are never inserted as interpolation knots, and
queries after a source horizon fail. This changes neither quote clocks nor
calibrated model parameter clocks.

The raw GBP/USD pricing fixture has EUR, GBP, and USD discount curves with
mixed day counters; they now share a model grid for dates within all three
source horizons. The fixture's longest FX settlements extend beyond those
horizons, so full raw path valuation still requires longer quoted curves. The
adapter does not extrapolate them.

## Next DCF slice

Keep each raw currency discount curve and each raw index projection curve as
separate typed roles, even if a fixture maps both to one curve ID. Compile
contract dates before valuation: accrual start/end, index value/maturity and
fixing dates, and payment date remain distinct. For a floating coupon, use the
index's own accrual day counter for its projected fixing, then apply gearing
and spread once; use the leg's coupon accrual fraction for the signed payment
amount. Discount on the payment date with the leg currency's discount curve.
Observed fixings remain locked after their fixing date, while paid flows leave
ex-dividend marks and enter the paid ledger. Reject unsupported payment lags,
index conventions, or missing historical fixings explicitly until each is
covered by a raw-input acceptance case. The date separation follows ORE's
`ored/portfolio/legdata.cpp` Ibor leg construction and
`ored/portfolio/makenonstandardlegs.cpp` date-array checks; it must not be
replaced with a currency-specific shortcut.

## Raw calibrated EUR swap to closeout credit

`price_raw_calibrated_eur_swap_xva` accepts one raw single-curve EUR swap,
its ORE-format normal-volatility quote file beside `ore.xml`, explicit quote
specifications and swaption convention, and separately supplied **synthetic**
credit survival/recovery inputs. The included `scenario_eur_swap` normal quote
is a synthetic test quote, not a native ORE calibration result. Calibration
uses the exact ACT/365F model-clock view used by simulation; the underlying
ACT/360 source curve and its dated discounts remain available separately.
The existing calibration adapter binds the fitted model to the full model-view
digest, quote digest, as-of date and model clock. A source-clock curve or a
changed source curve fails binding.

The scenario grid unions observation, future swap fixing/accrual/payment,
default, closeout and margin observation dates. This slice has no active CSA
calls. One raw swap belongs to its declared netting set. The path pricer
preserves signed per-coupon paid amounts and checks their sum against the
ex-dividend date ledger. For each alternative default `t` and closeout `tau`,
only payments in `(t, tau]` enter the gap; each uses the explicit LGM numeraire
ratio `N(tau)/N(payment)`. Raw closeout is `V(tau) + gap` with zero collateral.
The credit bridge divides by `N(tau)` once and multiplies positive/negative
path means by exact synthetic survival decrements and loss-given-default.
Credit dates must equal as-of plus the ordered default dates; the credit day
count may differ from the ACT/365F model clock. The caller supplies already
dated survival probabilities, so this bridge does not convert credit times.
The paid ledger contains only post-as-of coupons from the scenario pricer;
as-of payments are settled at opening and earlier paid history is outside this
raw-input slice. Payment IDs encode shared lifecycle `CashflowId` components.
The synthetic quote and credit sources are labelled explicitly. The bridge
does not infer missing payment dates, numeraires, or synthetic FVA.
No funding value adjustment is calculated. The quote and credit inputs are
not a full native ORE XVA parity case.

## Deterministic named-index DCF and separate projection role

The `"contractual-accrual-period-forward"` mode retains the earlier
contractual-period convention and its recorded parity outputs. The explicit
`"named-index-forward"` mode compiles each supported
IBOR fixing, value date, index maturity and index accrual separately from the
coupon accrual and payment date. It uses the named index's projection curve for
`(P_proj(value)/P_proj(index maturity)-1)/index accrual`, adds the spread once,
multiplies by the leg's coupon accrual and signed notional, then discounts at
the payment date on the currency discount curve. Historical fixings override
projection; missing past or required today fixings fail. Paid flows on or
before as-of are excluded in this mode. Raw stubs, EOM schedules and payment
lags remain rejected by the raw trade adapter; manually compiled dated coupons
can be valued only when the exact dates and accruals pass named-index checks.

For an ordinary raw ORE request, the input adapter resolves
`Setup/Parameter[@name="useAtParCouponsTrades"]` into the typed
`RunRequest.use_at_par_coupons_trades` setting. Omission uses ORE's `true`
default; `false` selects named-index projection. The engine consumes the
resolved request and does not reread XML. The separate fixing-aware EUR swap
route currently supports only at-par trade coupons and rejects an explicit
override to `false`.

For the raw single-curve EUR test fixture, named-index DCF is
`9050.127674660887` EUR and the preserved contractual-period value is
`9048.993867165575` EUR. `build_raw_named_index_market` provides a separate,
explicit opt-in bridge from ORE-format deposit, FRA and swap quote lines to
the bounded dual-curve IBOR bootstrap. It requires a distinct projection
curve ID, exact quote specifications and a quoted discount curve, checks every
helper residual at `1e-10`, and records the raw quote digest. The example
projection quote file is synthetic test input; it is not part of the fixture's
original `ore.xml` market selection. The standard raw engine therefore keeps
its historical curve selection and report parity.

Before pathwise dual-curve valuation, derive the conditional joint payoff of
an index fixing and its payment bond under one domestic LGM measure. Keep the
initial projection-to-discount basis as dated input and evolve only the chosen
stochastic factor; evaluate a pre-fixing coupon as the conditional expectation
of `(fixing(T_f)+spread) P(T_f,T_pay)/N(T_f)` at the observation date. Lock the
observed fixing at `T_f`, retain a separately dated payment, and test the
Gaussian expectation against high-precision integration, the zero-volatility
limit, and cum-dividend martingales. A current-date projection ratio times a
payment bond is insufficient when the fixing and payment dates differ.

## Named-index conditional LGM coupon

`price_named_index_swap_paths` keeps the old contractual-period path pricer
separate. For the named-index path, a projection pseudo discount supplies the
dated initial ratio `P_proj(0,V)/P_proj(0,M)` only. It is **not** a tradable
bond. Let `F` be fixing, `V` index value, `M` index maturity, `P` payment,
`d` the domestic discount curve, and `B` the initial projection-to-discount
ratio adjustment. Before fixing, the conditional ratio under the domestic
payment-bond measure is

`B × P_d(t,V)/P_d(t,M) × exp[(H(M)-H(V))(H(M)-H(P))(ζ(F)-ζ(t))]`.

The index rate subtracts one and divides by the index accrual. The signed
coupon uses its separate coupon accrual and spread once, then multiplies by
the domestic `P_d(t,P)`. At fixing the ratio is realized and locked; later
marks use that fixing and the payment bond. At payment the signed amount moves
to the paid ledger and leaves the ex-dividend mark. The formula reduces to
the initial named-index DCF when volatility is zero and to a difference of
tradable domestic bonds when projection equals discount and `P=M`.

The raw IBOR quote bridge now checks the economic fields of each quote ID
against the helper: deposit settlement lag and index tenor, FRA start/end
months, and swap settlement lag, index tenor and maturity. A declared helper
cannot silently price a different ORE quote ID. This still does not claim
native stochastic ORE parity; the independent Gaussian quadrature and
cum-dividend tests cover the current bounded one-factor implementation.
