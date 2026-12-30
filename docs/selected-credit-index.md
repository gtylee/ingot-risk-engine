# Run-local selected credit quote index

The credit source adapters bind one selected market snapshot per call. A single
UTF-8 decode and row scan indexes the union of quote and recovery IDs in the
selected source curve definitions; curve-specific validation remains deferred
until the curve requests its keys. HazardRate, Benchmark and SpreadCDS
calibration can reuse that index instead of rescanning all unrelated market
rows for each reference. CCS builds one recovery value per selected reference
(and checks the exact bound curve, convention and market hashes before use).
The exercise path reuses a curve and its survival vector only for the same
reference and role-source ID within one exact selected-role snapshot. There is
no process-global cache.

The existing quote selection semantics are intentionally unchanged: ordinary
selected readers ignore unrelated garbage, accept compact or ISO as-of dates,
and reject malformed selected rows even at other dates. SpreadCDS retains its
compact-date and strict global row-shape check; direct hazard retains its
compact-date and inline-comment stripping behavior with the same strict shape
check. Identical duplicates pass; conflicting duplicates, missing selected
keys and non-finite selected values fail. A conflicting quote in one curve
does not poison an otherwise valid different curve. Tests check one decode,
alias and provenance identity, per-curve isolation, and source mutation.

## Measured impact

On the same Mac with the same Python environment, measuring the complete
`build_selected_ccs_credit` call over 8,200 unrelated rows plus two selected
rows per distinct synthetic HazardRate entity, six survival dates, one warmup,
five repeats; base revision `7753dd79` and this change:

| Distinct credit references | Baseline median | Index median | Ratio |
| ---: | ---: | ---: | ---: |
| 1 | 3.734 ms | 2.390 ms | 1.56× |
| 10 | 36.966 ms | 4.521 ms | 8.18× |
| 100 | 396.325 ms | 28.905 ms | 13.71× |

All three output provenance digests (which include the survival and recovery
values) match the baseline exactly. The benchmark is reproducible with
`scripts/benchmark_selected_credit.py` and the corresponding revision's
package on the Python path. These are local credit-source timings, not a
predicted full-portfolio XVA speedup.

The baseline and candidate installed wheels also ran the identical signed
mixed EUR cap/floor plus USD IRS paired ActualDate/NonePay source fixture
(8 paths, 32 default/closeout observations, pinned native witness described
in `mixed-capfloor-ordinary.md`). Both completed, and all 13 computed report
files matched byte-for-byte, including NPV, cashflows, compressed simulation
artifacts, XVA, exposures, collateral and raw/net cubes. This is a
before/after public CLI preservation check, not a new native scope claim.
