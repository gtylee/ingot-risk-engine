# MinimalSetup Sobol Brownian bridge stream

`ingot.simulation.sobol_bridge.SobolBridgeStream` reproduces the Gaussian
driver requested by the pinned ORE MinimalSetup simulation parameters using
the installed QuantLib `SobolBrownianGenerator`. The pinned input specifies
`SobolBrownianBridge`, seed 42, 1,000 samples, and an `81,6M` grid. Its omitted
`Ordering` and `DirectionIntegers` resolve in ORE to `Steps` and `JoeKuoD7`.
The adapter binds the resolved process times (including t0), calls `nextPath`
once per sample, then `nextStep` once per interval, and returns read-only
normals shaped `(step, factor, path)`. Chunk requests replay from the seed.
In the installed QuantLib 1.44 build, the first tested JoeKuoD7 samples are
identical for seeds 42 and 43. The seed is passed through to QuantLib; it is
not interpreted as NumPy-style scrambling.

The caller supplies the exact state-process factor order. For the two-currency
MinimalSetup cross-asset composition, the intended order is EUR IR, GBP IR,
then GBP/EUR FX. The `process_role` records whether the consumer is a domestic
cross-asset or LGM process. A matching random vector does not establish equal
state dynamics, calibration, measure, or scenario values between those models.
The adapter also does not replace the existing NumPy PCG64 stream.

Only the source's `Steps`/`JoeKuoD7` Sobol Brownian bridge, Exact grid, and
unlagged process dates are accepted. Other sequence families, alternate
direction integers, extra process steps, and MPOR event grids fail closed.
The maintained XML reader currently rejects two legacy MinimalSetup details:
the `Scenario` field and `EUR,GBP` calendar aliases. The focused test extracts
the pinned Parameters fragment, omits `Scenario`, and maps the calendar aliases
to ORE's `TARGET,UK` equivalents before resolving the grid. No native ORE
executable or reference output was used; tests compare against an independent
QuantLib generator with the same parameters.
