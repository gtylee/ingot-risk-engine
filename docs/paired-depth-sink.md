# Staged ActualDate paired swap storage sink

Ordinary CCS/IRS path pricing previously built full union-grid raw float64
and native stored float32 cubes, only to advanced-index the default and
closeout depths in the paired producer. The full public swap-mark API
continues to provide those cubes. The paired ActualDate swap producer now
uses an internal two-depth sink:

- The calibrated simulation still owns the complete union-grid states and
  globally ordered path IDs. Each child is a parent-bound contiguous path
  slice with the original full fixing-update grid and selected curve
  geometry; no simulation redraw or independent batch seed is introduced.
- Raw marks and deflation checks operate on the child union grid. The sink
  validates t0 across all slabs at raw precision and checks finite native
  deflation before selecting only the default rows and raw closeout rows.
- The final two owners are immutable native float32 arrays. Raw closeout
  marks are **not** labelled as discounted values. The reporting seam
  explicitly widens them to float64 for once-only default-date numeraire
  deflation; report depths and formatting are unchanged.
- Signed stored flows still use the original full path/fixing state and
  source flow adapter. Global exposure and PFE are still evaluated over the
  complete population, never averaged from per-slab PFEs.

StickyDate frozen-clock pricing and the heterogeneous cap/floor + IRS route
retain the existing full-mark producer. Public raw mark storage remains
float64. Both the one-million union mark guard and the separate one-million
aggregation-scenario cell guard remain unchanged. A 242-date, 2,048-path
example with three trades and five aggregation keys still exceeds those
limits; this stage makes no unsupported larger-scope claim.

Synthetic 263-path cases hold out both width 127 and 257 (uneven final
slabs). They assert exact global identity/axes, default and closeout depth
storage and the original t0 fail-closed behavior. Both native wire serializers
and the shared deflation seam are tested against the old float64 raw
closeout owner carrying those same rounded marks.

## Real-source acceptance

The signed CCS NonePay ActualDate source was independently regenerated
on 263 paths and 32 default/closeout pairs. Explicit slab widths 127 and
257 produced exact default and raw closeout depths versus full-union
pricing on the same generated path identity; the public installed wheel
also serialized the exact same full-union reference depths. Saved replay
reproduced all retained simulation and XVA reports byte-for-byte. The
installed baseline wheel at `7753dd79` and the candidate's ordinary CLI
outputs matched across **all 12 computed report files**.

A fresh pinned ORE differential on this odd-path source revealed three
pre-existing depth-0 one-float32-ULP differences out of 100,992 stored
cells (maximum €0.03125 on a roughly €500k mark); both closeout and both
signed-flow depths matched exactly. NPV, exposure, CVA/DVA and CVA
sensitivity reports matched native exactly. The known residuals are two
keyed raw display marks, one keyed netcube value and one COLVA balance
cell (€0.0001). The regression explicitly identifies those coordinates
and rejects other discrepancies. The old installed wheel produced the
same bytes as the candidate, so none is attributed to this sink change.

## Bounded public CLI performance check

The old and new installed wheels were run on the same three-swap,
75-monthly-default-date, 2,048-path, ActualDate/BothPay source within
both existing guards. The report-on arm retained all simulation/XVA
outputs; the report-off arm omitted cube filenames and disabled exposure
profiles, retaining NPV and XVA. Both arms had byte-identical outputs
(old/new): all 12 report-on files and both report-off files.

| Single-run measurement | Baseline wall | Width-256 trial wall | Final adaptive wall |
| --- | ---: | ---: | ---: |
| Report on | 10.245 s | 12.307 s | 10.993 s |
| Report off | 8.688 s | 10.120 s | 8.178 s |

The smaller fixed default slab was **not** adopted: source-pricing work
repeated per slab caused an observed slowdown at the existing guard.
The final sink retains the original adaptive slab size (up to 2,048)
and the 127/257 override remains a tested internal holdout. The adaptive
candidate's measured peak child-worker RSS was 465.73 MiB with reports
on and 403.38 MiB with reports off; launcher peaks were 85.56 and
81.16 MiB. The first measurement captured only launcher RSS (baseline
81.52/81.88 MiB), so there is no comparable old worker-peak measurement.
One controlled run per arm is not a durable performance claim. The
proven improvement is the elimination of full union result cubes and
retention of two native float32 mark depths; the remaining full
simulation, fixing state and double-precision exposure work are unchanged.
