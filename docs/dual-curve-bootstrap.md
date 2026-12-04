# Bounded dual-curve IBOR bootstrap

`market_builders.ibor` builds an index projection curve from typed deposit,
FRA, and fixed-float swap quotes. The graph supplies an independently built
discount snapshot as its prerequisite. Swap helpers use that separate discount
curve; every active helper is repriced and its quote residual must be at most
`1e-10` in rate units. The returned cache value holds only dated discount
factors, identifiers, a discount fingerprint, and diagnostics. A disposable
QuantLib projection curve can be reconstructed from it.

The bounded conventions are EUR-EURIBOR-6M and EUR-EURIBOR-3M (TARGET, two fixing days, annual
30/360 fixed leg), historical GBP-LIBOR-3M (UK Exchange calendar, zero fixing
days, annual A365 fixed leg), and historical USD-LIBOR-3M (US Settlement
calendar, two fixing days, semiannual 30/360 fixed leg). The IBOR accrual day
count is A360 except GBP A365F. ORE Engine `bf423b2bf`
`OREData/ored/marketdata/yieldcurve.cpp` and the pinned Academy and common
example conventions informed these exact helper choices. This module does not
parse ORE XML or claim current LIBOR market availability.

Quotes carry an explicit ID, kind, tenor, rate, and optional flag. Deposit tenor
must equal the index tenor; FRA `start x end` months must span that tenor; swap
tenors are positive whole years. QuantLib supplies spot, start, maturity, and
pillar dates using each supported calendar and convention. Missing required
quotes, duplicate pillar dates, incompatible convention objects, unsupported
tenors, and repricing errors fail closed. Optional absent quotes are skipped.
Each quote also carries the shared semantic `RiskFactorKey`. A supplied
`RiskFactorRegistry` must resolve that key to the same observed `QuoteKey`,
currency, unit, and representation. The registry digest is a declared cache
input, so mapping changes invalidate the projection node and its dependents.

The tests independently recover the EUR deposit rate from projected discount
factors and its ACT/360 accrual. They also check separate discount, projection,
and fixing shocks through the shared cache. This builder is not integrated into
the main raw ORE market, adapter, or engine paths.
