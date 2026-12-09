# Ten-currency raw calibration case

This is a **constructed market**, with independent executable native ORE
verification. It is not a captured historical market or live rate sheet.
The date (10 February 2020) makes the historical IBOR choices meaningful;
the quotes, trades and netting allocations are synthetic.

The case covers the exact ten currencies used in notebook 19. Each has a
separately bootstrapped local discount curve (overnight deposit and nine
OIS quotes) and term projection curve (term deposit and six swap quotes).
There are 170 instrument quotes and nine oriented CAD FX quotes. FX spot
and maturity settlement conventions are explicit and the portfolio has 20
term IRSs and nine deliverable FX forwards. The CAD calibration explicitly
uses compounded subperiod swaps. Negative/low-rate currencies, differing
coupon and convention clocks, joint calendars and HMMF are intentionally
retained.

| Currency | Overnight index | Term index |
| --- | --- | --- |
| CAD | CAD-CORRA | CAD-CDOR-3M |
| USD | USD-FedFunds | USD-LIBOR-3M |
| EUR | EUR-EONIA | EUR-EURIBOR-3M |
| GBP | GBP-SONIA | GBP-LIBOR-3M |
| CHF | CHF-SARON | CHF-LIBOR-3M |
| JPY | JPY-TONAR | JPY-LIBOR-3M |
| AUD | AUD-AONIA | AUD-BBSW-3M |
| NZD | NZD-OCR | NZD-BKBM-3M |
| SGD | SGD-SORA | SGD-SIBOR-6M |
| HKD | HKD-HONIA | HKD-HIBOR-3M |

Source: native Open Source Risk Engine commit
`bf423b2bfe863914618ff8062a28c58038a0d0ab`, which supplies
`Examples/Input/conventions.xml`, `Examples/Products/Input/conventions.xml`
and the index/calendar implementations in `OREData/ored/utilities`,
QuantLib and QuantExt. Existing named OIS and term-swap convention nodes
in this fixture were copied from those files; NZD/SGD OIS conventions,
the overnight-deposit references and CAD FX settlement conventions are
explicit authored contracts, not asserted to be a historical market
standard. ORE is distributed under its Modified BSD licence.

Independent native calibration evidence (fresh executable, separate source
copy): all 20 curve identities and all 170 pillar dates and discount
factors agreed at the native report's 8-digit resolution (max absolute
difference 4.993e-9). All 2,418 calibration payment discount factors
agreed at the 10-digit native report resolution (max 5.0e-11).
All nine oriented spot settlement adjustments agreed at the native
12-digit additional-result resolution (max 4.71e-13 CAD/foreign unit).
Candidate portable calibration re-prices all 170 configured instruments
within 1e-8 rate units, and exactly reproduces its own frozen curve nodes.
These are calibration gates, not a claim of ORE model calibration or
portfolio exposure parity.

The fixture also exposed a generic native helper discrepancy: explicit
numeric settlement lag in the standard QuantLib swap helper was not the
same as ORE's null/default lag. On 10 February 2020, the Japan holiday
affects an explicitly advanced joint fixed calendar whilst the JPY
LIBOR index value date follows its own fixing convention. Using the
native default resolves the pillar mismatch without a currency branch.
