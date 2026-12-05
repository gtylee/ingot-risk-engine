# Bounded futures and basis builders

`market_builders.futures` bootstraps named EUR/GBP/USD IBOR projections from
IMM money-market futures with QuantLib 1.44 `FuturesRateHelper`. Quotes are
exchange price points (`100 - percentage rate`); convexity is a decimal rate.
The adapter verifies the actual index value/maturity dates, index day count,
and discount-ratio contractual price to 1e-10 price points. Non-IMM dates,
duplicate IDs/pillars, other futures date rules, and overnight futures are
not admitted by this adapter.

`market_builders.basis` uses `IborIborBasisSwapRateHelper` for a standard
backward-generated Ibor–Ibor basis swap. The caller identifies the base and
other indices, the projection curve being bootstrapped, the known projection
snapshot, the distinct discount snapshot, settlement and calendar convention,
and each leg's payment frequency. The quote is a decimal spread on the base
leg. Its diagnostic separately discounts the helper's actual two coupon legs
and applies the quoted spread through the base-leg annuity; the residual is in
decimal spread units and must be at most 1e-10. Frequency must equal each
index tenor. Nonstandard ORE subperiod coupons, alternate spread placement,
payment lags, and mismatched explicit curve mappings fail closed.

These are bounded standalone snapshot builders. They do not alter the current
market registry, raw ORE parser, or top-level build graph. The pinned ORE
`yieldcurve.cpp` futures path uses `FuturesRateHelper` for MM futures; its
tenor basis path uses a richer `TenorBasisSwapHelper`, so unsupported ORE
features are not represented as equivalent here.
