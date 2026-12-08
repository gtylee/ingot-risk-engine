# Adapter coupling audit (`da1de7b`)

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

Scope: every Python file under `src/ingot/adapters/` at baseline `da1de7b` was
counted through an AST/import/source-reference scan (151 files including
package initializers), with manual review of the highest-coupling groups below.
The strongest coupling is to input semantics and output contracts, not to
directory names. This inventory records actionable ownership boundaries; it
does not propose renaming files as an architecture fix.

Coverage census: root-level adapters 33; `market_inputs` 19; `model_inputs` 10;
`product_inputs` 8; `report_inputs` 40; `risk_inputs` 5; `scenario_inputs` 36.
This census includes each subpackage initializer and sums to 151.

## Highest coupling: case-profile orchestration

These resolve one raw run profile, decide supported capabilities, or assemble
several source roles. Keep them at the adapter edge and keep profile-specific
assumptions explicit.

| Modules | Actual coupling | Owner / required acceptance |
|---|---|---|
| `minimal_setup_request.py`, `minimal_setup_request_files.py`, `minimal_setup_profile.py`, `minimal_setup_netting.py` | MinimalSetup analytics, file references, role contract, and supported CSA subset | ORE entrypoint owner; relocated/renamed files, renamed market selectors, unsupported active field rejection, source-byte mutation rejection |
| `minimal_setup_original_cli.py`, `minimal_setup_compat_cli.py`, `minimal_setup_outputs.py`, `minimal_setup_market.py`, `minimal_setup_market_source.py` | Capability routing and report/market assembly for the original MinimalSetup run | CLI/entrypoint owner; original XML dispatch, disabled analytics, alternate valid selectors, unchanged raw report bytes |
| `model_inputs/minimal_setup*.py`, `market_inputs/minimal_setup*.py`, `scenario_inputs/minimal_setup*.py`, `report_inputs/minimal_setup*.py` | Model calibration, simulation, and XVA interpretations of selected MinimalSetup roles | Model/XVA/report owners respectively; independent role mutation, path-count and clock checks, no unsupported-setting fallthrough |
| `scenario_inputs/orchestration.py` | Cross-product path and report execution ordering | Scenario owner; same outputs under renamed source paths and capability negative cases |

The staged source-view layer has already been removed at this baseline. Remaining
MinimalSetup modules are deliberate source adapters; do not move their fixture
semantics into reusable pricing or market-builder code.

The 39 names carrying that profile boundary are:
`market_inputs/minimal_setup_credit.py`, `market_inputs/minimal_setup_fx_vol.py`,
`minimal_setup_compat_cli.py`, `minimal_setup_market.py`,
`minimal_setup_market_source.py`, `minimal_setup_netting.py`,
`minimal_setup_original_cli.py`, `minimal_setup_outputs.py`,
`minimal_setup_profile.py`, `minimal_setup_request.py`,
`minimal_setup_request_files.py`, `model_inputs/minimal_setup.py`,
`model_inputs/minimal_setup_eur.py`, `model_inputs/minimal_setup_fx.py`,
`model_inputs/minimal_setup_gbp.py`, `model_inputs/minimal_setup_joint.py`,
`model_inputs/minimal_setup_lgm.py`, `model_inputs/minimal_setup_quotes.py`,
`product_inputs/minimal_setup_portfolio.py`,
`report_inputs/minimal_setup_analytic_contract.py`,
`report_inputs/minimal_setup_calibration.py`,
`report_inputs/minimal_setup_calibration_manifest.py`,
`report_inputs/minimal_setup_calibration_market.py`,
`report_inputs/minimal_setup_reports.py`,
`report_inputs/minimal_setup_simulation.py`,
`report_inputs/minimal_setup_volatility.py`,
`report_inputs/minimal_setup_xva_cube.py`,
`report_inputs/minimal_setup_xva_joint.py`,
`report_inputs/minimal_setup_xva_processing.py`,
`report_inputs/minimal_setup_xva_reporting.py`,
`report_inputs/minimal_setup_xva_source.py`,
`scenario_inputs/minimal_setup_diagnostic.py`,
`scenario_inputs/minimal_setup_joint_paths.py`,
`scenario_inputs/minimal_setup_joint_xva.py`,
`scenario_inputs/minimal_setup_native_coordinate.py`,
`scenario_inputs/minimal_setup_ore_compatibility.py`,
`scenario_inputs/minimal_setup_sobol_observation.py`,
`scenario_inputs/minimal_setup_swap.py`, `scenario_inputs/minimal_setup_xva.py`.

## High coupling: named market recipes and product source contracts

| Modules | Actual coupling | Owner / required acceptance |
|---|---|---|
| `market_inputs/exposure_eur.py`, `exposure_usd.py`, `exposure_usd6m.py`, `exposure_usd_in_eur.py`, `exposure_fx_vol.py`; `ore_eur_swap_curves.py`, `ore_exposure_eur6m.py`, `ore_exposure_market.py`, `ore_exposure_simulation_market.py` | Specific Exposure XML market roles, quote sets, curve recipes, and role-specific currencies | Market-source owner; exact source hashes, selected role/config mutations, independent cashflow repricing, unchanged accepted curve/report outputs |
| `market_inputs/curvebuilding_raw*.py`, `direct_zero.py`, `raw_funding.py` | Raw curvebuilding quote and convention schemas, with several reusable curve recipes | Curvebuilding source owner for XML/quote selection; `market_builders` owner for reusable mathematics; renamed source/config, alternate currency where supported, independent repricing |
| `product_inputs/ore_ccs.py`, `ore_bermudan_swaption.py`, `raw_capfloor*.py`, `minimal_setup_portfolio.py` | Product-specific ORE trade fields, exercise/fixing schedules, and payoff semantics | Product owner; source-term mutation, schedule/accrual checks, unsupported term rejection, independent price checks |
| `scenario_inputs/exposure_*` and `report_inputs/exposure_*` | Exposure source product, path, and report schemas | Exposure/product/report owners; keyed dates and IDs, exact payment inclusion, report precision and original source mutations |

These are valid adapters when they bind real source facts. Their adjacent reusable
schedule generation, valuation, calibration, and curve-solving mathematics
belongs in product, model, and market-builder kernels respectively. A move is
complete only when inputs are typed and source selection remains explicit.

## Medium coupling: shared ORE format and role resolution

`ore_input.py`, `ore_run_validation.py`, `ore_trade_input.py`,
`ore_trade_validation.py`, `ore_swap_request.py`, `ore_swap_portfolio.py`,
`ore_market_selection.py`, `ore_market_snapshot.py`, `ore_curve_inputs.py`,
`ore_market_segments.py`, `ore_market_fixings.py`, `ore_fx_conventions.py`,
`ore_xml.py`, `ore_market_build.py`, `ore_swap_pricing.py`, `ore_credit_input.py`,
`ore_capfloor_vol.py` form the reusable ORE-format boundary. They should own XML
parsing, selected role resolution, and conversion into typed values, while
delegating economic calculations to core. Acceptance: ORE default/fallback
semantics, missing configured files, renamed paths, alternate-currency roles,
and selected-role mutations must be tested independently from curve math.

The bounded implementation in this change centralizes only regular-file
resolution and exact-byte hashing in `source_binding.py`. It does not unify
source-role policies or curve recipes. Market selection and MinimalSetup
pricing-engine reads now use the same path/bytes/digest primitive; their domain
validation and error types remain with their adapters.

The model-input review found repeated parsing of calibration settings inside
the MinimalSetup profile adapter. That field-to-value conversion now lives in
`model_inputs/ore_lgm_configuration.py` and is selected by configured currency
from `OreSimulationModelInput`. MinimalSetup keeps its EUR/GBP, fixed process,
grid, and 11-point basket restrictions at its source-profile boundary. Market
recipe math is already routed through shared `build_selected_direct_zero_curve`,
`bootstrap_helper_curve`, `basis_cashflows`, and `root_finding` implementations;
the EUR/USD Exposure source modules still bind different pinned source schedules
and conventions, so deleting those adapters or making their quote sets
interchangeable would remove source validation rather than consolidate economics.

This follow-up consolidates shared Deposit/OIS/FRA/Swap helper construction:
the adapter resolves segment types, quote IDs, index identifiers and overrides,
fixed-leg convention fields, projection references, and discount dependencies
from raw ORE files. Quote-key decoding and IborIndex override resolution are
separate source-input responsibilities. The reusable market builder constructs
the resolved helpers and independently reports quote repricing. Exposure
EUR1D/EUR3M and USD1D/USD3M use this path; EUR and USD retain their own selected
source IDs, index terms, quotes, and discount-role bindings. Tests rename the
term curve and its conventions, mutate a raw USD quote, and independently
reprice every selected helper.

The distinct Tenor Basis Swap segment resolves its pay/receive indices, spread
placement, receive frequency, quote-key leg tenors, and both projection curves
from ORE. Its reusable same-currency valuation is in
`market_builders/tenor_basis.py`; the pinned USD6M adapter still owns the raw
Exposure source pin and its bounded Compounding / spread-on-receive scope. Its
21 raw pillars reprice within `1e-10`; this is a helper diagnostic, not a claim
of native ORE off-pillar curve or XVA parity. Cross-currency basis remains a
separate instrument recipe and is not routed through the same-currency kernel.

## Lower coupling: typed serialization and calculation bridges

The remaining report, risk, product, model, and scenario modules were checked
for raw XML/path reads, fixture names, currency/date/grid literals, and imports
of source-specific adapters. Most are typed report serializers or adapters from
already-resolved inputs into generic kernels. Keep CSV schemas and ORE field
names at report/product boundaries; keep model calibration, risk-factor
mapping, path evolution, and valuation routines in their existing core owners.
Acceptance is contract-specific: exact row keys/units and stored precision for
reports; shape/order/identity checks for path bridges; Jacobian and bump
invariants for risk; quote residuals and independently repriced instruments for
curve/model builders.

## Next safe work

The first bounded run-context slice is implemented for the original MinimalSetup
request. One immutable `MinimalSetupRunMarketContext` carries a combined EUR/GBP
market build per explicitly selected pricing, LGM-calibration, and FX-calibration
role. Deterministic report marks and funding, direct-zero calibration rows, FX
calibration targets, and the joint scenario calibration consume those same
role-scoped curves. Each role retains its own selected-configuration identity;
contexts are not collapsed just because their curve mappings currently match.
Every consumer checks the request's raw source hashes and the resolved role
signature before reuse. The existing EUR/GBP MinimalSetup profile remains a
bounded adapter, while the generic ORE selector test covers renamed input files
and an alternate GBP role. Native simulation/XVA parity is still outside this
context change.

1. Extend run-scoped role-context reuse to other ORE entrypoints only when their
   resolved role signatures, source hashes, and economic objects match. Keep
   pricing, calibration, and simulation roles separate when ORE selects
   different objects.
2. Remove repeated deterministic market construction at those call sites only
   after identical resolved role signatures and source hashes are proven.
3. Split any oversized adapter at an actual ownership boundary; do not split
   solely to meet a line-count target.

Regression gate for each step: original raw inputs and report bytes unchanged,
renamed entrypoint/referenced files still accepted, alternate currencies accepted
only when selected mappings and quote semantics support them, and malformed or
unsupported source inputs fail before calculation. No native ORE acceptance is
claimed by this audit.
