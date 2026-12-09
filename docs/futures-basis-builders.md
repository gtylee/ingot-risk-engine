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

`adapters.ore_market_segments.build_raw_ore_imm_futures_segment` selects the
pure USD LIBOR 3M MM Future configuration in pinned ORE source
`OREData/test/input/yieldcurve/mm_future/before_ibor_start`. It reads its
curve config, Future convention, and dated market quote rows, retaining the
source `MM_FUTURE/PRICE/...` IDs and 100-minus-rate price scale. It checks
that the selected projection and discount curve IDs are self-contained,
preserves the configured A365 curve clock, and independently reprices all
three monthly IMM contracts within 1e-10 price points. Mixed deposit/swap
segments, alternate quote units, other exchanges and convention fields fail
before bootstrap. The repo's EUR 3M/6M ORE basis configuration uses
`Tenor Basis Two Swaps`; `reject_unsupported_ore_basis_segment` identifies
that mismatch explicitly. Raw basis ingestion remains unsupported because
its contractual helper is not the Ibor–Ibor helper above.
The raw selector checks an exact allowlist of selected curve, segment and
Future-convention fields. Explicit pillar choices, including `StartDate`,
are rejected because the bounded helper uses its maturity pillar. The pinned
ORE source test verifies SHA-256 hashes of the curve config, conventions and
market quote bytes before checking contractual prices; a changed external
fixture cannot silently pass as the reviewed configuration.
The selected curve's `Tolerance` must be present and equal the pinned
`1e-12` value; the current builder does not accept arbitrary ORE bootstrap
accuracy settings. The pinned-source test uses the staged public source corpus (see [portable CI fixtures](parallel-unit-tests.md)), or the explicit `INGOT_PINNED_ORE_ENGINE` override for an external source tree. It checks all three file hashes before using their bytes.
