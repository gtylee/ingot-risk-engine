# Deferred linear16 calibration fixture

The four case XML files are reproduced byte for byte by
`tests.integration.novel_multicurrency.active_mixed_stress_cases.stage_active_mixed`
with `variant="linear16", samples=4, seed=2939`, based on the public ORE example
definitions used at native replay commit `bf423b2bfe863914618ff8062a28c58038a0d0ab`.
ORE-derived material remains under the [upstream notice and licence](../../../../docs/third-party/ORE-LICENSE.txt).
Shared ORE inputs are not duplicated: all nine pinned shared-input hashes match
the public checkout staged by `scripts/stage_test_sources.py`.
The original active CHF and other calendar edits are unchanged.

`oracle.json` records the untouched native run's calibration report hash, exact
ordered equity and WTI row digests (compact JSON string arrays; no header), and
the native nominal report inventory. The independently traced nominal 14/3 split
is from replaying PRICING then XVA root/lookup order, not a field of ORE's final
CSV. The same-wheel calibration-disabled control checks that the complete set of
41 previously emitted analytic payloads is unchanged, not that all 41 equal ORE.
No native binary, frozen native results in the executable, or access to
the historical development checkout is required in CI.
