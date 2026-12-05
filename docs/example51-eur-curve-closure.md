# Original Example 51 EUR curve closure

`market.example51.build_example51_eur_closure` reads unchanged original ORE
`Examples/Input` files for the 5 February 2016 Example 51 pricing selector.
It resolves the `xois_eur` EUR discount role and the `default` EONIA and
EURIBOR 6M forwarding roles. The dependency graph has one shared `EUR1D`
node for EUR discounting and EONIA, followed by `EUR6M` for EURIBOR 6M.

The source `EUR1D` curve uses its one EONIA deposit and 31 OIS quotes.
The configured OIS payment lag, annual fixed leg, Actual/360 day count,
following adjustment, backward schedule, and one-day rate cutoff are passed
to QuantLib. The `EUR6M` curve uses its one index deposit and 13 swap quotes
with a distinct EUR1D discount handle; its FRA segment has no quotes and is
recorded as empty. The 50Y projection swaps extend beyond the 30Y OIS strip,
so the terminal discount segment is extrapolated for their valuation.

Every source helper is checked by an independently priced contractual rate:
deposit discount ratio, OIS swap fair rate, or dual-curve swap fair rate.
Residuals are retained per original quote ID in decimal rate units and must
be within `1e-10`. The immutable snapshots retain dated curve knots, quote
IDs, shared roles, the graph digest, and source file SHA-256 hashes. Repeated
builds with identical source bytes return equal snapshots. The builder never
adds zero-rate quotes or accepts another required currency implicitly.

This is a bounded EUR dependency closure, not a full Example 51 market or
trade pricing result. Other forwarding indices and non-EUR discount curves
in the selected ORE configuration require their own supported builders.
