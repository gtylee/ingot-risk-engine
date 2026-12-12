# Source-independent European equity option pricing

The equity option lane is a deterministic, typed building block. It neither
imports FastRisk code nor introduces a second Black pricing implementation.
It uses the same QuantLib Black formula as INGOT's existing FX option kernels,
with separate, explicitly selected equity market inputs.

## Supported scope

- Positive-strike European calls and puts, cash settled on a future expiry
  date, on an equity quoted in the option payment currency.
- Positive quantity in underlying units and position of +1 (long) or -1
  (short). The returned price per unit is for a long option; NPV is the signed
  currency amount, not a percentage or number of shares.
- Strictly positive observed equity spot, two independently named dated
  log-linear discount-factor curves (payment and dividend), and a selected
  unshifted lognormal Black volatility for the option's exact expiry and
  strike. Each curve and the volatility clock keep their own conventions.
- Zero volatility is the deterministic-forward limit; negative rates are
  represented by discount factors above one. No default rate or dividend is
  inferred.

## Usage

Construct `EquityOptionContract` from
`ingot.domain.equity_option`, and `EquityOptionMarket` from
`ingot.market.equity_option`. A market binds an `EquitySpotQuote`, two
existing `DatedCurve` values, and an `EquityBlackVolatilityPoint` with
explicit quote, source and configuration identities. Call
`ingot.products.equity_option.price_equity_option(contract, market)`.

From the repository root:

```sh
PYTHONPATH=src python examples/native_equity_option.py
```

The input data in that example are synthetic. If (D_r) denotes the payment
discount and (D_q) the dividend discount to the named expiry, the forward
and standard deviation are

```
F = S * D_q / D_r
stddev = annual_volatility * sqrt(volatility_year_fraction)
```

QuantLib's Black formula evaluates the call or put using the forward, strike,
standard deviation and payment discount. The signed NPV is quantity times
unit price times the long/short position. The result contains the selected
curves' individual content identities and complete market identity, along
with the intermediate forward, the volatility time, and the discount
factors, without exposing QuantLib objects.

## Boundary and validation

The general native `ingot.run(AnalyticsRequest(...))` deterministic portfolio
route now accepts equity option contracts alongside swaps and cash bonds.
`NativeEquityMarketSelection` binds the exact selected spot/volatility data
and common curve inventory by ID; the product result is retained under
`result.pricing.equity_options`. See
[Native Python pricing and analytics](native-python-api.md) and
`examples/native_mixed_portfolio.py`.

ORE XML routing, equity surface building, sensitivity reporting, simulation
and XVA remain separate responsibilities. A surface adapter must supply the correctly
selected volatility point (not an unrelated ATM quote). Pricing rejects
mismatched quote identities, currencies, market dates, duplicate curve-role
identities, unavailable curve horizons, unsupported model/volatility
representation, and option settlement outside the stated scope. In
particular, physical/deferred settlement, early exercise, premiums,
cross-currency/quanto and equity lifecycle or expiry-day settlement
observations are not represented. Do not infer those features or claim their
support from this lane.

Tests compare against a separately constructed QuantLib
`VanillaOption`/`AnalyticEuropeanEngine` for different currencies and
nonflat curves, check put-call parity, zero-volatility limits, position size,
independent market bumps, and state isolation. These establish the stated
pricing contract, not a fresh native ORE example parity claim.

## Source-selected original MarketRisk equity scope

The engine also accepts an explicitly named, independently resolved forecasting
curve via `EquityOptionMarket(forecast_curve=...)`. In that case the equity
forward uses
`spot * dividend_df / forecast_df`, while the option payoff uses the separate
payment discount factor. Unspecified forecasting retains the original
single-funding-curve contract. Equality of curve IDs requires equality of
their contents. Independent QuantLib tests verify both curve roles and
non-degenerate spot, dividend and volatility shocks.

The original ORE MarketRisk equity portfolio can now be repriced using
`reprice_market_risk_equity_scope(ore_xml)`. It selects both actual European
equity options from the unchanged raw portfolio, resolves the native market
roles and builds the complete named payment/forecast raw curve dependencies
with existing source helper and cross-currency builders. The source
`ForwardPrice` dividend curve is built from its explicit single forward quote,
the source spot, and configured forecasting rate; native ATM spot and
12 total-variance expiry nodes use the configured shift grid. The explicit
same-currency premium is discounted on its contractual pay date, not removed.
The results preserve the ten source input hashes for independent report
consolidation.

This particular original source is **degenerate**: raw 6M forward quote
12.75 for each equity against spots 7517.71 and 2415.07. Respecting those
source quotes gives flat dividend rates 12.79947 and 10.52199 (decimal), so
the FTSE long put reaches effectively its discounted strike limit, and the
SPX call has zero value. No fitted change to source market data is made.
A separate native scratch run (unchanged par-enabled configs, only the two
equity trades selected and unrelated curves report disabled) verifies:

- ordinary FTSE base NPV EUR 2,996,203.315147184, native 2,996,203.315147;
- sensitivity base NPV EUR 2,996,193.00; SPX zero;
- all three raw sensitivity rows, eight par sensitivity rows, and six
  scenario rows exactly equal native output, including trade-currency amounts;
- all 16 GBP par quotes match at 12 decimals, and both full 16×16 par
  Jacobians (82 nonzero entries each) reconcile within 1.01e-12;
- all 26 configured equity spot/ATM volatility configuration rows match
  native, although their monetary P&L vanishes in this source.

This scope does not claim nonzero equity sensitivity parity from these
original data. The source sets dividend simulation false; dividend node
shocks are not active. Separate forecast-index node risk is deferred (the
forecast source curve is explicitly retained). Source model/market styles
other than the named European BlackScholesMerton single-forward, flat-ATM
contracts are rejected. Other original portfolio product families are
outside this equity route. No oracle output participates in INGOT valuation.

Fresh verification:
`INGOT_NATIVE_ORACLE=1 python -m pytest tests/integration/test_native_market_risk_equity.py`.

## Ordinary ORE XML: equity forward and European options

A separate source-selected route prices one equity name in its own reporting
currency through the ordinary INGOT CLI. It supports future cash-settled
EquityForward and European EquityOption trades, including one explicit,
same-currency option premium with its own payment date. No example name or
reference output enters valuation.

The fixture at `tests/fixtures/ore_equity_linear/Input/ore.xml` has independent
payment and equity forecasting yield curves, an observed spot, a one-quote flat
dividend yield, and a one-quote flat ATM lognormal volatility. The forward
price uses the dividend and forecasting curves; the contract payoff and option
premium use the payment curve. Spot acts on all three products; volatility acts
only on the options. The cashflow report preserves ORE's expected option flows
and premium; native ORE emits no equity forward cashflow row for this trade.

To run INGOT from a temporary raw-only case (after installing the package):

```sh
case_dir=$(mktemp -d)
cp -R tests/fixtures/ore_equity_linear/Input "$case_dir/"
(cd "$case_dir" && ingot Input/ore.xml)
```

The CLI publishes ordinary NPV, cashflow, sensitivity, scenario, and sensitivity
configuration CSVs. Sensitivities are configured relative spot and absolute
zero-yield or volatility bumps with forward delta and both directions for
gamma. The named forecast node is a different factor from the payment curve;
standalone premium discount sensitivity is visible at its own date.

The independent pinned ORE C++ outputs live under
`tests/oracle_records/equity_linear/`, with source and output digests, executable
fingerprint, and comparison tolerances. Both the original six-month case and
the one-year holdout (all eleven market marks changed) matched every field in
the five reports on the pinned run. Each case has 3 NPV rows, 3 reported
cashflows, 15 sensitivities, 30 up/down scenarios, and 13 configured factors.
Fresh native tests also change the premium payment discount, maturity payment
discount, forecast rate, dividend, volatility and spot one at a time. The
premium-date discount changes only the premium-bearing option; volatility
does not move the forward.

```sh
python -m pytest -q tests/integration/test_equity_linear_original_cli.py
INGOT_NATIVE_ORACLE=1 INGOT_ORE_EXECUTABLE=/path/to/pinned/ore \
  python -m pytest -q tests/integration/test_equity_linear_original_cli.py
```

This is not general equity ORE compatibility. The source adapter intentionally
requires raw direct-zero yield curves with a fixed A365 clock, a flat dividend
yield and flat ATM implied-volatility source, explicit aligned sensitivity
nodes, and no market-role fallbacks. Smiles, multiple underlyings, cross-currency
or quanto trades, delayed or physical exercise, additional results, par and
cross-gamma risk, equity simulation and XVA are outside this route. The older
source-selected original MarketRisk par lane above remains separate.

A sensitivity benchmark's name must be unambiguously a yield-curve key,
not an index key. Native ORE attempts to parse index names before ordinary
yield lookup in the simulation market, even when no index mapping is
declared. INGOT conservatively reserves the whole `CCY-INDEX` and
`CCY-INDEX-TERM` spelling (any three-letter leading token) for this check,
including names that a particular ORE build might not recognise. It also
rejects a forecast physical curve shared with an index forwarding mapping,
because ORE prioritises that mapping. A distinct yield name such as
`USD-EQUITY-CARRY-ZERO` works; ordinary pricing can still use an explicitly
selected physical curve named `USD-LIBOR-3M` without sensitivity.
In the independent mixed-expiry holdout, native ORE produced the same three
NPVs and four cashflows for both names, but the index-style name left its
sensitivity and scenario reports empty. INGOT rejects that sensitivity
request instead of marking an incomplete calculation complete.

The declared benchmark must also be the **only** applicable yield alias
for that physical forecast curve in both selected and default configurations.
Native scenario-market lookup takes the first mapped alias; an earlier alias
can erase sensitivity rows while a later alias may work by accident. This
scope rejects both, without changing ordinary-only valuations or excluding
aliases in unused configuration sections. Supporting duplicate aliases later
would require explicitly proving how those aliases are materialised and
selected in the native scenario market.

For sensitivity, the equity curve configuration ID must match the simulated
underlying name. Otherwise native ORE can use the payment curve for carry,
with the wrong scenario base despite correct ordinary NPV. The volatility
configuration ID must also match the underlying for option pricing or an
active sensitivity run: native ORE uses that ID to find the equity itself,
so an independent alias can drop every option or omit configured volatility
factors. Ordinary-only forward pricing does not use the volatility ID.
The simulated equity name itself must also avoid the reserved index spelling,
because the native dividend-curve lookup uses the same index-first resolver.
Ordinary-only pricing is unaffected by this additional sensitivity guard.
