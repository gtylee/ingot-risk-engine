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
