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

## Shared Setup and report options

`OreReportRequest.setup_options` is a small request-scoped evidence ledger,
not a claim to cover every ORE Setup field. Each row records the configured
value, effective value, native default, status, owner, and reason. The current
shared output contract is:

| Option | Effective behavior | Status |
| --- | --- | --- |
| `Setup/csvSeparator` | Defaults to `,`; a configured single CSV-safe character is used by ordinary NPV and cashflow writers, including CSV quoting. | Consumed by the ordinary report writer. Prepared publishers and staged calibration companion CSVs without this delimiter owner reject a non-comma request before publication. |
| `Setup/reportNaString` | Defaults to `#N/A`; configured text is used for missing NPV and cashflow fields. | Consumed by the ordinary report writer. Prepared publishers and staged calibration companion CSVs without this NA owner reject a custom value. |
| `Setup/csvCommentReportHeader` | Pinned native default is `#`; a custom marker is not rendered by this Ingot boundary. | The default value is native-inert; a custom value is unsupported and rejected before publication. |
| `sensitivity/outputJacobi=Y` with `parSensitivity=N` | Pinned PricingAnalytic emits no Jacobian or inverse artifacts in this context. | Explicitly native-inert; the no-par plan omits those outputs. |

Omitted `csvSeparator` is the native comma default and retains the existing
comma output bytes. `csvSeparator` changes only serialization; it does not
change priced values. Unknown or active analytic options remain subject to
their route's existing fail-closed checks. `active=N` does not select an
analytic or publish its artifacts.

File-list precedence is separate from parameter precedence. Portfolio,
market-data, and fixing file members retain declaration order in the selected
ordinary list routes; source manifests bind the ordered files and their
content hashes. Duplicate Setup/analytic parameter names remain rejected as
ambiguous even though native parameter maps can replace earlier assignments.
`curveConfigOverride` is consumed only by the generic ordinary one-swap NPV
and cashflow route. That route overlays `YieldCurves/YieldCurve` entries by
`CurveId` before the existing typed curve-recipe parser runs; absent IDs fall
back to the base configuration, and unselected IDs are inert. The bound
override path and digest remain in the request and are rechecked before
publication. Missing or malformed files, duplicate families or IDs, and
changed non-yield families fail before report publication. Native Pricing
controls verify one live EUR discount-curve override and unused GBP and
unmatched-ID controls. MarketRisk, fixing-aware special pricing, and other
analytics remain guarded because this route-specific evidence does not cover
them. On the pinned ordinary swap, native NPV moves from `1335.214177` to
`464.388736`; Ingot reports `464.38873596034` for the live override. An
unused GBP curve and an unmatched override ID preserve NPV and cashflow bytes.
`conventionsOverride` and `referenceDataOverride` remain unsupported. Do not
infer broader list or override support from these rows.
