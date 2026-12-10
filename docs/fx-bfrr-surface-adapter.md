# ORE FX BFRR surface adapter

`ingot.adapters.market_inputs.exposure_fx_smile.build_exposure_fx_bfrr_surface`
binds the selected ORE raw market configuration to its ATM/RR/BF quote rows,
configured delta axes, FX option conventions, spot quote, calendars, and the
two named yield curves. Pass the already-built curves selected by ORE as
`domestic_curve` and `foreign_curve`, and pass their exact `Yield/CCY/ID`
references. The result implements QuantLib-style `blackVol(date, strike,
extrapolate=True)` (and `black_vol(date, strike)`) so a pricing adapter can
consume it anywhere it accepts an FX Black volatility term structure. The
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

The source market dispatcher now routes selected `Dimension=Smile` FX
volatilities through this builder after the source-selected yield curves are
available. The resulting surface is retained under the configured FX volatility
reference and retained in the selected market, but the current source FX
option pricer rejects BFRR surfaces before pricing because the Python surface
is not a QuantLib `BlackVolTermStructure` and has no verified strike-dependent
option engine. Standalone native volatility-point agreement does not establish
end-to-end FX option NPV support. ATM `BlackVarianceCurve` handling remains in
the same dispatcher.
