# ORE report dispatch contract

`dispatch_ore_capability()` returns an `EngineCapabilityDispatch`. For a
source report route, `report_request` is the parsed, immutable
`OreReportRequest` from `ingot.reports.ore_request`; each active analytic is an
`OreAnalyticRequest` containing its name and parameter mapping. The dispatcher
parses this contract once and carries it with the prepared result. Analytic
lanes should consume that contract instead of reparsing XML or inferring the
request from a sample filename.

The route owns capability selection and shared request handoff. A product or
risk lane owns its calculations and publishes its own typed artifacts. A lane
may request a nested calculation (for example, scenario XVA sensitivity)
through its adapter contract even when the corresponding standalone analytic
is inactive. Such a nested request must retain its own parameters and must not
be synthesized from a filename or an unrelated active flag. Unsupported
parameters remain explicit blockers.

For original CLI publication, the report manifest distinguishes overall
`complete` from `core_analytics_complete`. The latter requires each requested core analytic
(NPV, cashflow, simulation or XVA) to have a requested main artifact marked
`COMPLETE`; additional results and market calibration do not satisfy that
predicate.
Supplemental analytics can remain `PARTIAL` or `UNSUPPORTED`; their artifact
statuses and blockers remain in the manifest. The CLI returns success when
core analytics are complete while logging a partial status. Consumers that
need the entire request must check overall `complete`.

Source adapters should resolve market roles through the common market and
configuration readers and bind quotes to their raw source records. For
example, a fixed/float cross-currency adapter can request the USD 1D and 3M
yield curves plus the USD/TRY FX role through this same route, without adding
trade- or example-specific dispatch conditions.
