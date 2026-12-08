# Source-built MinimalSetup EUR proRata fit

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

`fit_minimal_eur_ore_convention(actual, model_configuration, max_alpha=...)` consumes the resolved EUR curves and eleven source targets. The typed model configuration is read from the selected EUR LGM block, including its ACT/360 model clock, piecewise alpha grid, initial values, kappa, and `FloatSpreadMapping=proRata`. The adapter checks the source simulation hash and curve clocks before calling the shared proRata calibration kernel.

Pinned `OREData/ored/model/lgmbuilder.cpp` lines 62–82 replace the configured alpha grid with the increasing calibration-expiry times for a piecewise bootstrap and initialize the buckets from the configured `0.01`. The eleven targets remain QuantLib Black prices evaluated on the configured constant 10% lognormal surface; no extra raw quotes are introduced.

Pinned `lgmbuilder.cpp` requires an **empty reversion time grid** for constant reversion. The adapter rejects a nonempty grid and unsupported mappings. Its returned `MinimalEurOreConventionFit` records the source curve and projection digests, source simulation hash, selected model clock, alpha parameters, and independent target residuals.

The focused source tests independently compare proRata floating-leg cashflows with QuantLib and check the analytic payoff against split Gaussian quadrature. On the pinned source, the first and last alpha buckets are `0.002723325977822455` and `0.004543448635407187`; the maximum market-price residual is below `1e-8` per unit notional. These values are calculated from source inputs and are not fitted to recorded output.

This adapter follows the supported source proRata payoff mapping in INGOT's analytic kernel. It remains a bounded Python implementation check; no ORE C++ executable was run, so native calibration or engine parity is not claimed.
