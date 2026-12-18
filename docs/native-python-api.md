# Native Python pricing and analytics

This is the guide for file-free `ingot.run(AnalyticsRequest(...))` calls and the separately prepared `CompressedAnalyticsRequest` near the end. It does not describe every ORE-file route or the [explicit AAD APIs](aad-architecture.md). Those have a different, broader source scope; compare [current status](current-status.md). Start with the examples and [notebooks](../notebooks/README.md).

INGOT exposes a native, in-memory pricing and analytics entrypoint. Callers
provide typed portfolio contracts, market inputs, fixing history, selected
market bindings and optional scenario, credit and risk configuration. The
request/result boundary contains no QuantLib handles and requires neither
XML/CSV files nor an output directory.

## Market and portfolio

Use `MarketInputs` with:

- `DatedCurve`: explicit dated discount factors, source clock, log-linear
  discount interpolation and extrapolation policy.
- `NativeCurveRecipe`: typed `DepositQuote` and `SwapRateQuote` inputs
  (decimal rates) with explicit tenors, settlement calendars, business-day and
  accrual conventions. Native recipes bootstrap log-linear discount nodes
  using the shared rate-helper builder. Vanilla swap helpers use the QuantLib
  spot-start, backward schedule convention and explicitly configured coupon
  projection and EOM policy. Set `discount_curve_id` for a separate selected
  discount curve when building a term-index projection curve. Recipes may be
  supplied in any order; the dependencies are resolved before pricing.

`MarketConfiguration` selects discount curves by currency and projection
curves by registered named index. `MarketResult.built_curves` and
`curve_calibrations` retain the actual resulting dated curves, source identities,
helper input/implied quotes and residuals. Missing or cyclic dependencies,
unresolved index conventions and duplicate helper pillars fail closed.
Source quote identity and discount dependency identity are hashed into each
built curve. Quote bootstraps and deterministic coupons restore the caller's
QuantLib settings and do not read arbitrary global fixing history.

For deterministic swap pricing and sensitivity, pass
`run(request, demand_scoped_market=True)` to build only the portfolio's
discount and projection curves and their transitive bootstrap prerequisites.
The same selection applies to every sensitivity bump. The returned market
contains the built subset and its corresponding role bindings. The default
call builds and returns the full supplied market. Requests for simulation,
exposure or XVA require the default market scope.

The deterministic lane prices fixed and registered term-IBOR or overnight
swaps. Exported `FXForward` and `CapFloorTrade` types are not a guarantee that this native analytics dispatcher accepts them; those products currently use the represented source-file lanes. All legs must be in the reporting currency. Overnight coupons use
their explicitly selected named-index forwarding curve, including when it
differs from the discount curve. Each swap leg has explicit schedule rule,
stub dates, EOM, payment lag, calendar and day-count terms. `NativePricingResult`
contains trade NPVs and optional cashflows retaining separate projection and
discount curve identities.

### Request-scoped index conventions

Select a standard index by its name, or supply its actual configured economics
when the source declares a different or unknown family. For example:

```python
from ingot import IndexConventionRegistry, IndexOverrideSpec

conventions = IndexConventionRegistry(definitions={
    "CAD-LOCAL-3M": IndexOverrideSpec(
        identifier="CAD-LOCAL-3M",
        fixing_calendar="CA",
        day_counter="A360",
        settlement_days=1,
        business_day_convention="MF",
        end_of_month=False,
    ),
})
```

Supply `index_conventions=conventions` on `MarketInputs` for an already
resolved dated market, and select the index's actual curve ID in
`MarketConfiguration.projection_curves`. Fixings remain keyed by the named
index and fixing date. For typed standalone yield calibration, supply the
same registry on `CalibrationRequest` and use `CalibrationResult.to_market_inputs`
to transport the calibrated nodes and declarations together. This preserves
helper conventions, source identity and independent discount/projection
selection. An inline `NativeCurveRecipe` with a custom selected index must
instead use that standalone calibration route. Conflicting declarations fail
closed; an empty registry preserves the established library defaults.
Source-calibrated and XML-translated markets also carry an immutable
`index_convention_identity` receipt. Removing or substituting their registry
without its matching source binding fails; ordinary curve-node bumps preserve
the receipt. Caller-created markets may omit the source receipt.
Native stochastic paths also retain the selected index registry identity;
the shared coupon binder and exact path slices check that identity before
reusing the generated state.

A registry is immutable and belongs to one request (not a global configuration).
Resolved schedules, coupon evaluation and valuation receipts bind the selected
declaration; isolated QuantLib workers preserve fixing identity between
requests. Deterministic native fixed/term and compounded overnight swaps,
ordinary XML-to-native term swaps, native local term-swap/FX-forward LGM paths
and their frozen-model initial-node/spot AAD are the verified paths.
The native NumPy exact-event route also supports simple compounded
overnight swaps with source-declared fixing lag, adjusted endpoints,
additive spread and explicit history. See the [overnight path contract](native-overnight-paths.md).
The opt-in sparse native float64 graph also supports the same bounded
compounded overnight marks and initial-node/spot AAD (with observed asof
or strictly future fixings). The older scalar graph, specialized ORE
Exposure adapters, compression, cap/floor/bond and quote/model-calibration
adjoints are not generalized by that extension. A configured index still requires an
implemented QuantLib currency, calendar and day-count convention; this is not
an arbitrary new QuantExt calendar implementation. The separately verified
[mixed cash holdings and contractual financing request](native-mixed-bond-exposure.md)
retains its standard-index term-coupon scope; it explicitly rejects a
custom registry or embedded bond/repo coupon override.

### Staged single-currency path API

The separately exported `prepare`, `simulate` and `value` functions split
native LGM swap preparation, path generation and valuation. `prepare` accepts
single-currency fixed/term swaps and the supported compounded overnight
coupons; `simulate` generates paths for that prepared swap plan, while
`value` consumes the supplied scenarios. The overnight slice requires its
declared fixing lag, adjusted endpoints, additive spread and explicit fixing
history. It does not enable multicurrency FX or stochastic FX-smile paths.
One European equity option is also accepted by `prepare`, but it uses
caller-supplied log-spot states with `value` and does not run the swap
simulation stage.

### Mixed deterministic portfolios

The native `Portfolio` can also contain `BondContract` and
`EquityOptionContract` values alongside swaps. The new
`NativeProductMarketInputs` field on the request binds product-specific
market data without duplicating yield curves:

- The cash bond contract identifies its reference discount and optional
  income curves directly by ID. Floating segments use the common
  `MarketConfiguration.projection_curves` named-index selection for every
  resolved index. `BondCouponLeg` and `BondRateStep` specify sequential,
  stepped coupons; `PrincipalSchedule` specifies amortisation; non-credit
  fixed/IBOR bonds may declare `BondExCouponTerms`. Settlement quotations
  are on outstanding face.
  `BondCreditTerms` provide the exact selected hazard/survival curve and
  recovery when the contract carries a credit curve ID.
  Optional `NativeBondSecuritySettings` bind a continuous security spread,
  income-spread policy and recovery step to the security ID; without
  security settings the existing unspread bond kernel defaults apply.
- `NativeEquityMarketSelection` identifies an underlying by its typed spot
  quote and binds explicit expiry/strike Black volatility points. Its named
  discount and dividend curve IDs reference the same `MarketInputs` curve
  inventory (including quote recipes). A point must match the contract's
  exact expiry and strike; no smile or ATM substitution is implied.

Both products are in the reporting currency and use the existing independently
validated deterministic pricers. All curves resolve once per market state,
and the general trade NPV records preserve portfolio order and identify the
product type. `NativePricingResult.bonds` includes `BondPrice` records with
settlement/accrued amounts, clean/dirty quotations, contractual payments
and expected recovery cashflows. `equity_options` retains each
`EquityOptionPrice` and its resolved market identity, forward and volatility
lineage. The existing `cashflows` tuple remains swap coupon records;
bond-style flows are not forced into that shape, and the equity option
does not publish a fictitious fixed expiry cashflow. Setting
`cashflows=False` suppresses both swap coupon and bond cashflow details
while retaining product-level values.

Two model-specific optional bond contracts also join the deterministic
portfolio:

- `CallableBondContract` wraps an ordinary fixed bond and explicit
  unconditional full-principal Bermudan exercise rights. A
  `NativeCallableBondModelSelection` provides the security's
  `HullWhiteCallableModel` mean reversion, volatility and lattice steps, or
  `G2CallableModel` with independently supplied two-factor parameters.
  The same common reference/income curves and security spread settings
  are selected; there is no implied calibration or credit-risky tree.
- `ConvertibleBondContract` wraps a fixed coupon bond with European whole
  physical conversion at the final adjusted payment date. Its
  `NativeConvertibleSettings` select the security's
  `IssuerCreditSpreadQuote`, one exact maturity volatility quote ID and
  CRR step count. The selected equity spot, dividend and risk-free
  market is shared with equity options. The QL TF-CRR lane requires one
  flat reference/equity risk-free curve and a flat dividend curve, on the
  same model clock as the volatility, and settlement equal to as-of.
  A separate ordinary security spread is rejected.

The result retains `CallableBondPrice` and `ConvertibleBondPrice` under
`pricing.callable_bonds` and `pricing.convertible_bonds`, including model
identity, exercise/issuer terms, clean/dirty quotations and signed amounts.
Optional payments cannot be represented as certain realised cashflows;
neither model emits such rows. The two models require ex-payment marks;
requesting same-day settlement flows is rejected.

Two additional deterministic products use the same market inventory:

- `InflationBondContract` wraps a fixed or redemption-only bullet bond with
  explicit CPI index, reference index level, observation lag and interpolation.
  Set `NativeProductMarketInputs.inflation_curves=(...)` to supply its exact
  `InflationCurve` ID, index, currency and as-of; the named curve carries its
  own monthly CPI history and optional seasonality. `pricing.inflation_bonds`
  retains nominal monetary and per-100 quotations plus curve and CPI evidence.
  An uncertain principal deflation floor requires a CPI option model and is
  explicitly unsupported.
- `MbsPoolContract` represents an observed mortgage pool balance on the
  valuation date. It explicitly supplies WAC, pass-through coupon, term,
  calendar/remittance delay, prepayment rule (`MbsConstantCPR`, `MbsPSA`,
  or `MbsRefinancingCPR`) and the named discount curve ID. An optional
  `NativeMbsSecuritySettings` selects a continuous discount spread, not OAS.
  `pricing.mbs_pools` retains the projected principal ledger, signed
  cashflows, per-100 quote and weighted-average life.

See [CPI bonds and mortgage pools](deterministic-inflation-mortgage-bonds.md).

Two deterministic **securities financing** contracts reuse the underlying
ordinary bond, its principal ledger and the common market configuration:

- `BondForwardContract` selects the underlying bond's explicit income
  curve for carry, plus its separate forward payoff discount curve ID.
  Strike is a total currency amount or a per-100 quote, with an explicit
  clean/dirty basis, long/short direction and cash/physical settlement.
  See `pricing.bond_forwards` for accrued interest, carry and entitled
  bond cashflows, net forward payoff and any dated compensation payment.
- `BondRepoContract` values an **already drawn** financing cash leg with
  explicit financing principal, coupon schedule, payer direction and
  `include_security_leg` decision. The bond's income curve discounts
  the financing liability; the common named-index bindings select term
  or overnight funding projections. `pricing.bond_repos` separates
  the cash and security NPVs and retains their respective cashflow evidence.

Both contracts require an explicit income role, non-credit plain
underlying bond and ex-payment marks. They reject unsupported settlement
and credit-dependent conventions, rather than substituting cash bond or
swap prices. See [bond forwards and repo](bond-financing.md) for the
distinct date clocks, units, native source conventions and limitations.
Setting `cashflows=False` suppresses all detailed financing payment
rows, including the nested repo security cashflows, while retaining NPVs
and curve identities.
Cashflow suppression also removes the CPI/MBS detailed rows but preserves
the underlying valuation and source receipts. All products are still
restricted to reporting currency in this native dispatcher. Callable,
convertible and CPI wrappers reject extended cash-bond terms that their
specialised engines cannot represent.

This deterministic mixed portfolio capability does **not** enable non-swap
simulation, exposure, XVA or sensitivity, broader ORE callable/convertible
engines, equity exercise beyond European or FX conversion. Requests combining
those products with unsupported analytics reject before market pricing.

## Single-currency LGM scenario and credit

`ModelConfiguration` binds explicit LGM parameters and the selected model
discount curve. `NativeScenarioConfiguration` specifies observation dates
starting at as-of, path count, Sobol seed and PFE quantile. The supported native
scenario lane prices fixed and named term-IBOR **indexed** coupons (not
at-par coupons or overnight path accruals). All legs must use the reporting
currency. The model discount curve must be the selected pricing discount
curve; projections may use distinct curves.

The exact-event grid is the union of the caller's ordered observations and
future contractual fixing/payment dates; the caller's horizon must include
every future payment. The date-to-process coordinate is explicit
(ACT/360, ACT/365F or ACT/ACT ISDA); exact source dated discount values are
preserved independently of the curve clock. LGM dynamics use the supplied
numerical process coordinate, as in the existing LGM process; model parameter
metadata separately retains the source curve clock. The current lane takes
caller-specified parameters, not an unverified externally calibrated fit.
The QL Steps JoeKuoD7 Sobol bridge is deterministic; its seed is retained in
the path identity but changing the seed does not necessarily produce an
independent randomized Sobol sample. No ORE pseudo-fixing interpolation is
used: a floating coupon's fixing is realized at its actual contractual
fixing date.

`NativeExposureResult` contains raw and once-deflated trade mark cubes
([trade, path, date]), exact path identity, netting assignments and raw and
deflated EPE/ENE/PFE profiles by netting set. Netting is done on each path
**before** taking positive/negative parts. Payment-date marks are ex-payment.

`NativeCreditConfiguration` specifies one exact counterparty/own static
credit pair per portfolio netting set, with typed hazard or survival nodes
and recoveries. Credit survival is sampled on the effective scenario dates,
retaining the credit curves' own dated clocks. CVA/DVA integrate deflated
exposure against right-endpoint survival decrements with no second discount.
The effective grid and integration rule remain explicit. This is a bounded
uncollateralized static model, not CSA/MPOR, dynamic credit or funding XVA.

## Rate sensitivity

`NativeSensitivityConfiguration` selects semantic `ShiftSpec` factors.
`native_zero_node_factor(curve_id, date)` identifies a continuously
compounded zero rate at a supplied non-as-of `DatedCurve` knot;
`native_quote_factor(curve_id, quote_id)` identifies an observed decimal
rate in a curve recipe. Only selected portfolio curve identities and their
recipe dependencies may be bumped. Quote bumps rebuild dependent recipes,
while zero-node bumps reconstruct dated discount nodes. Each shifted market
is separately repriced using the shared finite-difference kernel; output
contains delta, gamma, cross gamma and scenario valuations. This is
deterministic portfolio NPV risk, not XVA Greeks or model recalibration.

`AnalyticsSelection` determines requested outputs. XVA implicitly computes
and returns the simulation and exposure dependencies. Sensitivity computes
the base pricing internally even when pricing output was not requested. All
selected analytics must be supported; no partial result is published on
failure.

## Run the examples

```bash
python examples/native_python_pricing.py
python examples/native_python_xva.py
python examples/native_mixed_portfolio.py
python examples/native_optional_bonds.py
python examples/native_equity_option.py
python examples/native_convertible_bond.py
```

All use explicitly constructed sample inputs, not market data. For a step-by-step runnable explanation, see [native swap portfolio, XVA and quote risk](../notebooks/12_native_swap_portfolio_xva_and_risk.ipynb) and [native mixed bond and equity portfolio](../notebooks/13_native_mixed_portfolio_pricing.ipynb). Both need no ORE app or raw input files. Import the request and result classes from the public package (for example, from ingot import AnalyticsRequest, AnalyticsResult, run); their implementation is separated in domain/analytics_request.py and domain/analytics_results.py rather than a single analytics module. The XVA
example uses different discount/projection clocks, GBP rate quotes, seeded
LGM paths, explicit credit curves and rebootstrap-based quote sensitivities.

Validation includes independent QuantLib swap and helper instruments,
zero-volatility pathwise cashflow discounting and static credit integration,
nonzero stochastic paths, exact bilateral netting of equal and opposite
trades, quote/node bump repricing, and fixing history isolation.

## Ordinary ORE convergence boundary

`ingot.adapters.native_request.native_swap_request_from_ore` translates a
resolved ordinary ORE request, market snapshot and built market into a
native pricing request. It accepts only single-currency swaps with the
registered or explicitly configured term index conventions and exact
log-linear discount nodes, and checks the actual selected role/source provenance before translating.
The typed native price and cashflow PVs agree with the equivalent ordinary
ORE input fixture; the existing ordinary ORE engine/report route has not yet
been switched. There is no hidden fallback from an unsupported conversion.

## Optional native AAD entry points

The default `run(AnalyticsRequest)` dispatcher described above is unchanged.
Separately selected typed numerical APIs support deterministic NPV AAD,
bounded deposit/swap quote-bootstrap adjoints, and frozen-model
multicurrency LGM/FX initial built-node and oriented-spot NPV/CVA/DVA
sensitivities on local term swaps and deliverable FX forwards. Separate
explicit plans support the bounded stochastic curve-quote bridge,
regenerated LGM/FX model-parameter paths and resolved model-volatility
basket projections. Frozen collateral/MPOR and exercise payment kernels
replay a selected native policy; they do not differentiate the decisions.
The ordinary installation and NumPy forward path do not load Torch.

```sh
python -m pip install -e '.[aad,test]'
python examples/native_python_aad.py
python examples/native_python_aad.py --numpy-only
```

Read the [AAD architecture](aad-architecture.md), [current multicurrency
source contract and API](aad-multicurrency-lgm.md) and [performance
scope](aad-multicurrency-performance.md). Those opt-in APIs are not selected
by an ordinary ORE XML or `run` request. The separately selected XML
`--scenario-backend torch-cpu` option is conditional-mark **forward** pricing
only; it does not infer or combine raw quote/model or collateral/exercise
derivatives. See the [source CCS graph](aad-ore-frozen-source-ccs.md) and
[frozen-policy contract](aad-collateral-mpor.md) for separately prepared
risk plans.

## Optional net-only compressed portfolio request

`prepare_compressed_portfolio` resolves the original local fixed/term-IBOR
swap and deliverable-FX-forward contracts into signed linear cashflow
coefficients on their exact legal-net/currency/curve/fixing geometry. Its
model-independent `CompressedPortfolio` includes the original source and
an auditable contribution map; it can be reused across compatible curve
values, model parameters and scenario selections.

`CompressedAnalyticsRequest` is a separate explicitly selected request
object passed to `ingot.run`. It binds the actual dated market, model,
scenario, credit and FX spots, plus the optional CPU backend. The current
implementation executes native multicurrency LGM with static bilateral
credit and computes net-only NPV, EPE/ENE/PFE and CVA/DVA. It preserves the
original event grid and can drill down to an original trade on the same
paths; it does not produce a full per-trade cube or claim native ORE float32
report parity. Other models, product types and collateral/exercise policies
fail closed. See the [executable example and precise scope](super-swap-compression.md).

## Scope still to integrate

For the ordinary default dispatcher, native swaption-model calibration, multi-currency stochastic paths, FX,
cap/floor, exercise, collateral/MPOR, funding, broader quote recipes (OIS,
FRA/futures, basis, etc.), bond/equity scenario/risk analytics, XVA sensitivity and ordinary ORE adapter
convergence remain separate work. Unsupported request combinations fail
closed; existing source-bounded ORE routes are unchanged.
