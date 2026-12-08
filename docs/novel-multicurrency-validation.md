# Independent economically changed portfolio validation

This opt-in suite is deliberately **not** an additional claim of full original
ORE example parity. It creates new trade combinations from the genuine pinned
ORE contract templates and market, convention and pricing-engine files at
`bf423b2bfe863914618ff8062a28c58038a0d0ab`. The generator changes trade IDs,
notionals, directions, rates, terms, maturities, netting sets, reporting base and
simulation seed. The market quotes and conventions are unchanged; no fitted
adjustments or synthetic expected output enter the INGOT process.

Run with an independently available native executable built from the pinned
source (the actual executable identity should be recorded for each verification):

```sh
INGOT_NATIVE_ORACLE=1 \
INGOT_PINNED_ENGINE_SOURCE=/path/to/Engine \
INGOT_ORE_EXECUTABLE=/path/to/ORE \
python -m pytest -q -s tests/integration/novel_multicurrency/test_portfolios.py
```

Each case archives raw input from Git, stages separate candidate/native trees,
verifies identical source hashes, and runs INGOT first. It requires native to
price every declared trade (no silently dropped trades). Scenario spot shocks
are independently specified raw quote changes, not native output replay. Large
native report files remain in the temporary test workspace. Known gaps result in
explicit expected-failure diagnostics only after native validates the source and
the specific old defect is confirmed; once repaired the same tests pass without
changing tolerances. An unexpected error or residual is a test failure.

## Initial observed evidence

Initial candidate `737aab3`, Python 3.12/QuantLib 1.44; native ORE 1.8.15.0
instrumented diagnostic executable from the pinned revision (SHA-256
`ae65e8687006bb1e08ceaeaf13d8f925e9a4f4f92b23b5a0a0951574bc7cf8d6`).
The six opt-in tests executed in 31.77 seconds: **1 pass, 5 explicit known gaps**.
The first two are concrete defects now assigned to separate production owners;
the fixture does not assert they remain defective after repair.

| Book / probe | Changed economics | Result on initial candidate |
| --- | --- | --- |
| Regional treasury | EUR €7.5m pay-fixed 6Y IRS; USD $11.2m receive-fixed 8Y IRS; GBP £4.25m receive-fixed 5Y IRS; two EUR/USD and USD/GBP forwards, three counterparties/netting sets; GBP reporting base | Four of five NPVs match within £0.0000005; GBP IRS £415.90 residual. Run a separate three-IRS cashflow request because the ordinary mixed FX-forward cashflow report is unsupported. All 86 cashflow keys align, 76 cashflows reconcile including GBP fixed leg. |
| Inverse spot shock | Independent relative ±1% GBPEUR node, keep raw EURUSD and GBPUSD quotes fixed | Native delta +£2,102.0008065 and gamma −£42.040015. Initial INGOT delta −£11,835.82488249, gamma +£236.71649765: missing traded-cross FX dependency and improper reporting conversion. |
| Cross-currency funding | EUR/USD 4Y non-reset and 5Y reverse resettable CCS; source USD notionals $17m/$8m and corresponding scaled EUR notionals; EUR 12bp/USD 2bp spreads; 64 Sobol paths, seed 137 | Full requested source CLI status 0, 2 exact NPV rows, 58 cashflows max PV residual €1.55e−7, 30,978 trade and 15,489 net cube rows max €0.0039; exposure native rounding ≤€1; all XVA/Basel fields exact, CVA €15,199.59. |
| Funding plus local IRS hedge | Add the 6Y EUR IRS to the same CCS netting set | Native prices all three; INGOT rejects because the CCS route requires principal-exchange cross-currency contracts for every swap. No partial NPV published. |
| Rate-option hedge | New 5Y long EUR cap (€2.4m, strike 1.9%), 6Y short EUR floor (€1.85m, strike 0.3%), USD IRS, three netting sets, EUR report | Native prices all three; INGOT ordinary cap/floor adapter rejects the genuine source's term-volatility interpolation setting (requires explicit OptionletVolatilities). |
| Money-market hedge | €13.5m short 6M FRA with 20bp strike; $9m four-year averaged FedFunds OIS, two netting sets; 64 paths, seed 271 | Native prices both and runs exposure/XVA; INGOT currently requires unchanged Exposure FRA entrypoint and publishes only an incomplete receipt. |

The funding book is a genuinely new, complete **requested** NPV/cashflow,
simulation and CVA configuration. DVA, FVA and curves are not requested; no
claim is made about those analytics. CCS with a conventional local IRS in the
same netting set remains a separate composition gate. None of these tests
weakens the existing eleven-entrypoint acceptance gates.

## Diagnostic detail for the treasury defects

The original GBP swap uses a configured coupon `FixingDays=2`, whereas the
underlying GBP-LIBOR-6M index has zero-day settlement lag. At-par coupon
forecasts must use fixing-calendar value/next-coupon dates, not payment accrual
boundaries. On the first period the forecast endpoints are 5 Feb to 5 Aug
2016, whereas contractual accrual is 9 Feb to 9 Aug. GBP discount and
projection curves independently match native on 60 monthly report dates to
less than 9e−16; the existing `ql_ibor_coupon_projection_period` helper evaluates
all ten native floating fixing values within 4.84e−11. The defect is coupon
forecast-period selection, not a currency-specific curve or quote calibration.

The inverse FX node shock must never independently translate the two foreign
legs into reporting currency when a configured direct traded-pair quote
exists. First price the EUR/USD forward in its sold currency with the direct
EURUSD quote, then convert that local result to GBP using GBPUSD. The native
forward stays unchanged in both EURGBP shock directions, as do the other
unrelated trades; only the EUR swap's GBP conversion moves. The diagnostic
compares the actual native ±1% node bump separately from the ordinary base
valuation, so the GBP coupon discrepancy cannot hide FX risk misvaluation.
