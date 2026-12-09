# INGOT architecture and folder contract

This is the design contract for all changes. It describes intended ownership, not a claim that existing code already meets every rule. Fix violations when touching the relevant code; do not introduce new ones.

## Non-negotiable rules

- Implement ORE file compatibility, using ORE C++ as the boundary for conventions and generalisation. Prefer QuantLib for supported maths; do not reimplement it without a demonstrated reason.
- Core code must be currency agnostic. Resolve currency, index, calendar, day count, tenor, fixing, discount/projection curve, collateral, FX orientation, model factors and market configuration from explicit typed data. Currency-specific logic is allowed only where the corresponding ORE/QuantLib convention requires it; keep it in the convention registry or resolved adapter, document the source and test it. Never infer a currency from an example name, hardcode EUR as a default, or assume two currencies share a curve.
- No example-specific IDs, paths, expected outputs or test fixtures in production code. Source-specific bounded adapters must declare their scope and fail closed, not masquerade as general support.
- Dependency direction: adapters and orchestration consume domain and numerical kernels; kernels do not import XML readers, CLI, report writers, validation/oracle data or tests. Shared types and errors belong below adapters. Do not add cycles or duplicate implementations.
- No compatibility facades for obsolete internal imports. Update callers, tests, scripts and notebooks together; preserve the external ORE file contract, not old internal paths.
- Prefer cohesive Python modules under 20 KB; split by responsibility, not arbitrary line count. Keep initializers small.
- Every material convention change needs a focused numerical regression, non-EUR or alternative-config evidence where applicable, and missing/mismatched-input rejection. Never weaken tolerances to make a refactor pass.

## Performance and state ownership

- Resolve source inputs, conventions, contractual schedules and selected market objects once per compatible valuation context. Reuse immutable prepared terms in calibration and scenario loops; rebuild only dependencies affected by an economic change.
- QuantLib isolation belongs at the compatible valuation-context boundary, not at each coupon, trade or curve helper. Batch valuations in an isolated process where required. Set effective evaluation date, curve/trade coupon policy, fixing history, calendar adjustments and cashflow-inclusion flags before constructing instruments; restore state or retire the worker before switching contexts.
- Reuse only economically identical snapshots. Include effective settings, selected roles, source lineage, curve/model identity and relevant trade terms in reuse keys; never cache mutable QuantLib handles across incompatible contexts. Test conflicting A → B → A contexts against independent isolated results.
- Keep path and report matrices in typed arrays through computation; validate at the boundary and serialize once. Preserve native storage precision, report ordering, seeded path identity and configured numerical tolerances.
- Measure rather than guess. For material performance changes, record same-input baseline and candidate wall time, process/setup counts where relevant, and numerical/report equality. Prefer focused tests per lane and one parallel integrated regression; do not add validation layers that repeatedly perform the same work.

## Source folders

| Folder | Owns | Must not own |
|---|---|---|
| `src/ingot/` | Thin public API, CLI/engine orchestration, common typed curve/scenario/cube contracts | Example-specific branches; hidden pricing or reporting implementations |
| `adapters/` | Raw ORE XML/files, selectors, conversion to typed requests, source-scope checks | Mathematical pricing/calibration kernels; reference outputs |
| `adapters/report_inputs/` | Assemble typed report inputs from selected source configuration | CSV rendering or reimplementation of pricing |
| `adapters/scenario_inputs/` | Source-bound scenario/model/portfolio assembly and validation | Path simulation or generic product valuation maths |
| `domain/` | Immutable trade, request, valuation context, cashflow and result types; invariants | XML, QuantLib handles, mutable run state |
| `conventions/` | Explicit registry of ORE/QL conventions and index/calendar/day-count construction | Product pricing, fixture-specific overrides, currency guesses |
| `ore_definitions/` | Parse ORE simulation, market, sensitivity and stress definitions into typed specifications | Running scenarios or computing sensitivities |
| `market/` | Typed snapshots, configured market assembly, fixing and curve selection, market views | Special example orchestration, reports, duplicate curve maths |
| `market_builders/` | Reusable curve/surface bootstrap recipes, dependencies and numerical diagnostics | Pinned input paths/hashes, fixture assembly and test-only checks; move source binding to adapters |
| `numerical/` | Backend-neutral resolved numerical arithmetic, immutable curve/term geometry and graph kernels | XML, reports, alternate pricing/model implementations, implicit graph detach or backend fallback |
| `market_graph/` | Dependency graph, cache identity, lineage and rebuild planning | Currency-specific bootstrap recipes or hidden file I/O |
| `calibration/` | Reusable model calibration contracts, objective, solver and diagnostics | Raw source discovery, example IDs, implicit currency defaults |
| `calibration/lgm/` | LGM model parameters, swaption targets and calibration/pricing mathematics | Source XML, portfolio orchestration or hardcoded curve IDs |
| `calibration/minimal_setup/` | Transitional source-bounded calibration assembly; extract reusable model maths into generic calibration modules | New example-specific core algorithms; source binding belongs in adapters |
| `calibration/minimal_setup/joint/` | Transitional joint model calibration assembly and diagnostics | Permanent fixture-defined model assumptions; general joint calibration belongs in model-domain modules |
| `cashflows/` | Contractual schedules, accrual, fixing, payment and signed cashflow evaluation | Simulation, report formatting, currency-specific defaults |
| `capfloor/` | Optionlet contracts, quote/vol surface and pricing/stripping maths | Source-selection orchestration or example-only data |
| `products/` | Reusable product contract resolution and valuation (including options, exercise and lifecycle semantics) | Reading specific example files, duplicated curve/model building |
| `credit/` | Hazard/survival curves, CDS calibration and credit conventions | Netting exposure aggregation and funding XVA |
| `funding/` | Funding cost/benefit kernels and explicit survival/discount weights | Source parsing or collateral state construction |
| `simulation/` | Time grids, RNG, model transitions, measures, factor paths and numeraires | Payoff valuation, source-specific assembly, report writes |
| `scenario_pricing/` | Value resolved products on explicit scenario/curve states, with currency and measure identity | XML, data-source wrappers, exposure aggregation, hardcoded FX or rates currency |
| `portfolio_compression/` | Reusable, model-independent linear cashflow coefficient compilation and immutable legal-net/contract audit; explicit net-only execution requests reuse the existing model, pricing and exposure kernels | XML dispatch, implicit cross-netting, duplicate model/calibration or product economics, hidden compression of ordinary requests, per-trade float32 report parity claims |
| `lifecycle/` | Events, exercise, settlement, fixing history, chronological replay and state | Pricing shortcuts or implicit valuation currency |
| `exposure/` | Netting, EPE/ENE/PFE, closeout and CVA/DVA integration; explicit units and deflation | Instrument pricing, collateral ledger implementation, input/output parsing |
| `collateral/` | CSA terms, settled/pending VM, margin, MPOR gap flows and frozen balance mechanics | Product mark computation, source XML, funding model |
| `risk_factors/` | Canonical factor keys, representations, units, identities and registry | Bump arithmetic or repricing |
| `sensitivity/` | Configured bumps, repricing orchestration, delta/gamma/cross-gamma, par conversion and stress | Hardcoded selected curve IDs, duplicated pricing, report rendering |
| `market_risk/` | Explicit P-measure physical scenario batches and source receipts; exact valuation orchestration, weighted empirical loss reduction, conditional hard-interval tail refinement and separately labelled research proxies | Q-measure path generation, XVA/exposure/collateral, XML/report assembly, duplicate product or curve pricing, hard-coded currency/curve roles, treating learned error bands as certified bounds |
| `reports/` | Typed results-to-ORE schema rendering and publication; generic report analytics | Source-specific XML, pinned example references, pricing/calibration or oracle comparison |
| `provenance/` | Canonical hashes, manifests, source and model lineage, run identity | Numeric algorithms or oracle-output reuse |
| `validation/` | Independent comparison, tolerance/evidence contracts and acceptance status | Runtime dependencies or producing candidate prices from reference results |
| `validation/fast/` | Fast raw-only validation and recorded comparisons, explicitly distinguishing diagnostics from accepted gates | Claiming native parity without evidence or feeding recorded output into runtime |

Source-specific modules still present outside the adapter layer are migration debt, not a precedent. Move source selection to adapters, reusable calculations to their owner, and fixture assertions into tests. Do not relocate generic maths into adapters merely to pass a currency-string scan.

## Market-risk contracts

- Keep physical (P) scenario shocks separate from risk-neutral (Q) exposure/XVA paths. Preserve an explicit base valuation, ordered source factor definitions/units, currency and scenario IDs/weights. Signed loss is base PV minus scenario PV, including gains.
- Resolve all economic roles and currency conversions from the source portfolio and configuration. Reuse existing product, curve and AAD kernels; do not introduce an alternative pricing model in market-risk orchestration. Reject unsupported, mismatched or missing source data.
- Exact first: benchmark the best available full exact route on the same scenario population before adding any proxy. Separate plan/setup, fit/calibration, warm prediction, exact repricing and risk reduction costs.
- Use one weighted empirical VaR/fractional-mass ES implementation. A hard interval certificate is conditional on genuine proved/caller-guaranteed bounds; a learned residual envelope is only statistical. Budget-limited proxy results remain uncertified even at zero indicative width. Only a full positive-weight exact reference removes that dependency.
- Protect training/calibration/holdout independence, source identity, exact fallback outside the observed training envelope, and immutable scenario/valuation receipts. A training envelope is not the full statistical support of a distribution. Research results do not establish ORE parity or prospective guarantees.

## Other repository folders

- `tests/unit/`: focused tests mirroring the source ownership; analytic and synthetic checks, alternate currency/curve IDs and failure cases.
- `tests/integration/`: end-to-end raw file workflows, report schema and numeric parity; native executable comparisons opt-in.
- `tests/fixtures/`: immutable raw inputs and synthetic test data; never imported by production.
- `tests/oracle_records/`: historical comparison evidence only, never runtime inputs; do not overwrite records to make tests pass.
- `scripts/`: developer CLI tools, benchmarking and isolated validation harnesses; no alternative valuation implementation.
- `notebooks/`: runnable educational demonstrations of the public workflow; no reference output dependency, explanatory equations and intermediate values. Use INGOT first. Prefer explicit keyword arguments for function calls and contract constructors wherever the API supports them; leave unavoidable positional-only or variadic APIs in their documented order. Keep multi-argument calls readable.
- `docs/`: supported scope, mathematics/conventions, architecture, acceptance evidence and known gaps; distinguish current from intended capabilities.

## Review and merge discipline

Assign one owner per shared module, resolve shared contracts before parallel work, integrate in an isolated candidate and review that combined tree. Check import direction, actual currency/curve binding (including alternate configured names), seeded numerical regressions and report outputs. Run independent test processes via the documented parallel runner; keep native oracle and shared mutable fixtures isolated. Report skipped tests and open gates explicitly. Do not treat a green unit suite as fresh native ORE parity.
