# Ordinary pricing: alternate configured regional book

The ordinary raw XML route must not infer a currency from the name of an
example, a role, or the reporting denomination. It binds each swap to its
single local currency and selected local discount and index projection curves.
Cross-currency report conversion uses the selected direct or inverse FX
spot (with the source spot-settlement convention), once. Missing local
projection or FX dependencies fail closed. Mixed-currency swap legs remain
the separate CCS workflow.

## Fresh native verification

Stage a copy of the pinned native MarketRisk book's USD swap and deliverable FX
forward, using the original shared raw market, conventions, curve config and
fixing files (also distributed in the predecessor fixture). Select the original
`collateral_inccy` market configuration; its relevant discount and projection
curves are GBP1D, USD1D and USD3M respectively. Rename the XML entrypoint,
portfolio and trade IDs; set the swap notional to USD 13.7m, rate to 1.8805% and
counterparty/netting set CPTY_B. Change the forward to buy GBP 1.75m, sell USD
2.5m and mirror it, using CPTY_C. Run the original native executable at Engine
bf423b2 on an independent raw-only copy; run INGOT on another raw-only copy.

| Reporting currency | Trade | Native NPV local | Native NPV base | INGOT NPV base |
|---|---|---:|---:|---:|
| GBP | Rates-book-A | 258817.997006 USD | 185584.474280 | 185584.474280169 |
| GBP | FX-book-A | 11832.963403 USD | 8484.782039 | 8484.782038619 |
| GBP | FX-book-B | -8484.782039 GBP | -8484.782039 | -8484.782038619 |
| USD | Rates-book-A | 258817.997006 USD | 258817.997006 | 258817.997005910 |
| USD | FX-book-A | 11832.963403 USD | 11832.963403 | 11832.963402703 |
| USD | FX-book-B | -8484.782039 GBP | -11832.963403 | -11832.963402703 |

All six NPVs agree at native six-decimal reporting precision, including FX
pair reversal. Notional translation agrees at two decimals (GBP
9,823,533.63 for the USD swap under GBP reporting). The standalone GBP-base
swap cashflow run has all 60 native row keys and text fields aligned;
maximum local cashflow-PV difference is USD 1.50e-9 and maximum base-PV
difference is GBP 1.11e-9. FX ratio, discount factors and coupons differ by
less than 5e-11. The mixed forward run is NPV-only; this does not imply
ordinary mixed-product cashflow report parity. Tests capture the independent
native numerical targets without depending on native outputs at runtime.

## Volatility coverage restored

Ordinary raw source selection also binds cap/floor volatility from the
selected TodayMarket surface for a traded index, and retains only configured
normal term-volatility expiry/tenor/strike quotes. Missing grid points reject
before stripping rather than silently substituting a surface. The original
EUR cap/floor fixture retains its nine configured quotes, rejects a deleted
point, ignores irrelevant extra currency/index/expiry/strike quotes and
successfully strips its optionlets. The existing notebook introduction and
raw XML pricing walkthrough both executed in clean Jupyter kernels.

This checkpoint proves an alternate ordinary rates/FX configuration and
nonbase report conversion, not unrestricted curve recipes, nonbase
cap/floor, stochastic scenario, XVA or market-risk parity.

## Reporting conversion during raw FX risk

For a GBP reporting portfolio, keep the original USD swap and replace the
mirrored GBP/USD forwards with one EUR/GBP forward buying EUR 1.75m and selling
GBP 1.3m. Shift the GBP/EUR node by ±1% (the configured raw EUR/GBP quote
is inverse), while retaining the independent configured GBP/USD conversion
needed to value the swap in GBP. The GBP/USD conversion must remain present
even though it is not itself shifted; the selected sensitivity role must
provide it (a raw quote or pricing-role-only mapping is not a substitute).

Three fresh native ORE ordinary NPV runs on independent raw-input copies
gave portfolio GBP NPVs 382,524.910435 (base), 369,020.129695 (up) and
396,302.515027 (down). The swap's GBP
NPV is 185,584.474280 in all three states. The native raw-quote central
delta and gamma P&L are GBP −13,641.192666 and 272.823852, respectively.
INGOT reconciles base/delta/gamma within 9.84e−8 / 7.48e−8 / 1.32e−6.
This is a three-state raw-quote repricing comparison, not a claim of full
native built-node MarketRisk parity.
