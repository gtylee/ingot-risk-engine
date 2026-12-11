# ORE FX BFRR surface adapter

`ingot.adapters.market_inputs.exposure_fx_smile.build_exposure_fx_bfrr_surface`
binds the selected ORE raw market configuration to its ATM/RR/BF quote rows,
configured delta axes, FX option conventions, spot quote, calendars, and the
two named yield curves. Pass the already-built curves selected by ORE as
`domestic_curve` and `foreign_curve`, and pass their exact `Yield/CCY/ID`
references. The result implements QuantLib-style `blackVol(date, strike,
extrapolate=True)` (and `black_vol(date, strike)`). It is a Python surface,
not a SWIG QuantLib `BlackVolTermStructure` handle; adapters must query its
volatility/variance explicitly rather than pass it to a QuantLib handle
constructor. The
single-quote `build_exposure_fx_smile_quote` remains available to inspect a
particular quote row and its delta-derived nodes.

The surface reconstructs ORE's BFRR smile: broker butterfly premium fit,
configured RR sign, ATM and delta conventions, simple-delta strike
interpolation in log volatility, flat expiry extrapolation, and `V` or `V2T`
expiry interpolation. It consumes all configured delta and expiry pillars;
callers query by actual strike and expiry. Curves are supplied by the caller
because source assembly must use the exact configured curve objects.

## Verified native comparison

The pinned native ORE executable (`bf423b2bfe863914618ff8062a28c58038a0d0ab`,
`build/apple-make-relwithdebinfo-arm64/App/ore`) priced fresh isolated copies of
the staged Products inputs. The native mini portfolios contained EURCHF ATM,
10/25-delta wings and a 4M ATM/wing set, plus held-out EURUSD ATM and wing
options at 1Y and 4M. For each trade, the adapter queried the same exercise date
and strike as ORE and compared its returned Black volatility with ORE's
`additional_results.csv` `volatility`. The predeclared gate was absolute vol
difference `<= 1e-6`.

| Pair | Native option points | Maximum absolute vol difference |
| --- | ---: | ---: |
| EURCHF | 8 | `5.92e-9` |
| EURUSD held-out | 6 | `1.69e-8` |

These are market-implied volatility comparisons at ATM and off-ATM option
strikes, including expiry interpolation for 4M. They are not raw quote equality
checks. EURUSD's staged market data had two as-of spot rows; the native oracle
used the first (`1.03181717`), and the isolated held-out input was made
unambiguous with that same value before the fresh run.

## Unsupported configuration

The adapter fails explicitly for non-BFRR smile types, non-Cubic configured
smile interpolation, unsupported ATM/delta conventions, unsupported
calendars/day counters, unselected or mismatched curve references, malformed
or missing configured quote axes, and nonempty `TimeWeighting`. Surface time
interpolation currently supports ORE `V` and `V2T`. Do not route another ORE
surface convention through this adapter until it has its own native comparison.

The source market dispatcher routes selected `Dimension=Smile` FX volatilities
through this builder after the source-selected yield curves are available. The
MarketRisk FX-option adapter keeps that source BFRR surface and queries it at
each option's contractual strike. Its existing ATM expiry shocks are applied as
a parallel volatility change on top of the queried smile. ATM
`BlackVarianceCurve` handling is unchanged. The ordinary FX option adapter now uses the source's strike/expiry total
variance in a QuantLib Black calculation. Unsupported smile conventions and
configurations still fail rather than substituting an ATM curve. These are
ordinary and sensitivity-market adapters; they do not establish stochastic
BFRR path valuation.

## Fresh native option and quote-bump comparison

Using the pinned native ORE executable, a fresh temporary copy of the Products
input was narrowed to one European EUR/USD FX call. A duplicate as-of spot row
was removed from that isolated copy. The Python surface used discount curves
reconstructed from the same run's raw-source calibration report. At the
contract strike and expiry, the returned BFRR volatility agreed with native
`additional_results.csv` within `5.2e-10`.

The raw 10Y 25-delta risk-reversal quote and butterfly quote were each bumped
up by `0.0001` in separate copies and repriced natively. Using the ORE reported
cash-settlement discounting and premium cashflow, the absolute NPV differences
were below `0.00045` in all three cases. The native versus Python NPV changes
were:

| Raw market input | Native NPV change | Python NPV change | Change difference |
| --- | ---: | ---: | ---: |
| 10Y 25RR + 1bp | -13.314307 | -13.314307 | 0.000000 |
| 10Y 25BF + 1bp | 20.368170 | 20.368171 | 0.000001 |

These option results are a fresh EUR/USD 25-delta quote-bump check. The earlier
EUR/CHF and held-out EUR/USD ATM/wing volatility-point comparisons above cover
the 10/25-delta and interpolated-expiry coordinates; they remain separate
from a full MarketRisk dispatcher or independently built raw-market NPV
parity claim. The quote-bump exercise used native-calibration curve information
and native settlement discounting, so it isolates the smile calculation, not
the whole market construction. The public raw-source Products BFRR option
still needs the selected curve dependencies documented in
[scope reconciliation](market-risk-swaption-native-reconciliation.md).

## Stochastic AMC boundary

The scoped EURUSD + EUR-ESTER BFRR case does not establish stochastic path
valuation. Pinned native ORE completed ordinary pricing, cashflow and NPV
reports, then exited with status 139 while building the AMC cube; the same
failure occurred with a single thread. No stochastic BFRR parity claim is
made. The ordinary smile pricing and quote-bump checks above remain separate
from this failed simulation route.
