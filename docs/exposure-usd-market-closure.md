# Pinned Exposure USD curve closure

This bounded builder reads the unmodified `Examples/Input/{curveconfig.xml,conventions.xml,market_20160205.txt}` from PythonORE commit `e2dff507ce68d30a8f23aa067f4a7112270bf635`. It checks whole-file SHA-256 digests and the exact ordered 42 quote keys before construction. The valuation date is 5 February 2016. No ORE executable or saved curve output enters construction.

`USD1D` uses one overnight deposit and 19 Fed Funds OIS quotes. QuantLib 1.44 helpers receive the source's two-day OIS spot lag, annual fixed leg, ACT/360, following dates, two-day payment lag, backward rule, and one-day rate cutoff. Its curve uses log-linear discount factors and ACT/365F. `USD3M` uses four LIBOR deposits, four 3M FRAs, and 14 semiannual 30/360 fixed swaps on the US/UK calendar. Swaps are discounted with the bootstrapped USD1D curve. The USD3M XML leaves interpolation fields unset; the closure explicitly uses discount/log-linear/ACT365, the policy used here, and records this as a bounded assumption rather than an independently proven ORE default.

The returned curves are fixed-node QuantLib discount curves. This prevents a later change to QuantLib's process-wide evaluation date from silently changing the calibrated result. The builder restores that date after construction. Quote residuals, source hashes, source keys, and helper maturity dates are returned for inspection.

This closes only the source-backed USD1D and USD3M market inputs. The Exposure configuration also refers to `USD-IN-EUR` collateralized pricing discounting; its cross-currency curve dependencies and resulting USD cashflow discount selection are **not** supplied by this module. No claim of Exposure XVA closure or calibrated stochastic model follows from these two curves.
