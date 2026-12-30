# CCS paired NoLag replay of saved ORE cubes

The regular-grid Symmetric stored-default-cube route and this route are
separate. In the witnessed active EUR CSA, native rejects NoLag without a
configured closeout grid. With an explicit two-week paired grid, native NoLag
posts VM from default-date marks without delaying it by MPOR, then reads the
paired closeout mark for the net exposure. The uncollateralised trade profiles
still use default-date marks.

## Transport coordinates

- Depth 0: stored float32 **already-deflated** default-date trade PV.
- Depth 1: stored float32 **raw** closeout-date trade PV. Native
  `CubeInterpretation` divides each trade by the *same row's default-date*
  scenario numeraire, not the next observation's numeraire or a separately
  inferred closeout numeraire. The resulting ratios stay float64 through
  netting; no second float32 rounding before collateral subtraction.
- Optional depths 2 and 3: already-deflated positive and negative signed
  cashflows. ActualDate BothPay adds neither, NonePay adds both, WePay adds the
  positive depth and TheyPay adds the negative depth. StickyDate accepts
  NonePay only and does not add a flow again; this route supports it with
  depth-two transport and no stored flows.
- t0 is a single default PV per trade, not an extra closeout observation.
  The native post-collateral net cube is depth one in all scoped variants.

The adapter verifies the source/transport regular-grid dates, samples, calendar, day counter, mode,
positive supported weekly lag and depth layout. The original scope is one active
daily bilateral cash agreement with two-week MPOR, zero IA and remuneration spreads, and no
funding or additional stored depths. ActualDate extends the zero-term
same-currency scope to directional thresholds and MTAs for EUR reporting with
EUR or USD collateral. Variable timing is separately bounded to paired ActualDate NoLag, same-currency,
zero threshold, MTA, IA and spread agreements: 1W/2W/3W MPOR and 1D/1W/2W
call and post periods no longer than the legal MPOR. The paired CloseOutLag must
match the agreement MPOR and the stored generator metadata; this is an Ingot
support boundary, not a claim that ORE forbids every alternative combination.
Stored-default saved replay (Symmetric or either Asymmetric mode) retains its
original daily 2W timing scope.
StickyDate retains the original narrower scope. Malformed binding and unsupported requests fail before report
publication; the input cube files are never overwritten. Native auxiliary
reports and scenario cube re-export remain deferred and the manifest
continues to report partial completion for saved-cube replay.

## Binding both saved transports

The saved CCS adapter resolves the XML and CSA terms into one replay policy.
The same policy selects the cube layout, collateral calculation and payment
handling. The numerical kernels receive explicit inputs; report rendering
does not interpret MPOR XML.

Regular and paired replay both resolve the valuation grid and require the
trade cube's actual dates, calendar and clock to match it. Replay also checks
effective Sobol direction integers and bridge ordering against the selected
XML. A validated Ingot
producer receipt, when it claims either selected input in a simulation role,
must cover both trade and scenario files and match their byte hashes. Replay
carries this producer identity forward in its own receipt.

Native ORE pairs still work without a producer receipt. Native scenario rows
only carry integer date and sample indices, not a joint producer identity.
Date, layout and coordinate checks are necessary, but cannot prove that two
native files with identical axes came from the same run. A caller supplying
raw native transports remains responsible for keeping them together.

## One-pass paired XVA from XML

The ordinary `python -m ingot Input/pilot.xml` command now prices the bounded
paired case and publishes the supported XVA reports in one run, without
writing and reloading transport files. It requires active NPV, simulation and
XVA analytics, NumPy, a uniform grid with a supported weekly NoLag lag,
and a source-bound cash CSA configuration. The original release witness used
one bilateral agreement; [extended independent goldens](paired-mpor-extended-golden.md)
cover selected multiple active/inactive legal sets, including shared obligors.
ActualDate admits nonzero directional thresholds and MTAs at the original daily
2W timing with EUR reporting and EUR or USD cash collateral. The CCS/swap
StickyDate witness retains same-currency zero threshold and MTA terms;
the separately scoped [term cap/floor and IRS](mixed-capfloor-ordinary.md)
StickyDate case admits its witnessed directional EUR terms. Multiple legal sets
or option books cannot be combined with extended timing or nonzero IA/spreads.
BothPay can omit stored
flows under ActualDate; with `storeFlows=Y`, all four native ActualDate
payment modes use signed depths. StickyDate accepts NonePay without stored
flows and uses instrument-specific frozen-clock closeout pricing. The source
calendar preflight still isolates effective overrides.

ActualDate coupon fixings advance across the default/closeout union grid.
StickyDate advances fixings on default dates only, then values closeouts using
the default clock and the closeout scenario.
Only default-date scenario factors enter XVA. Both future mark depths first
round to native float32 storage; the raw depth-one closeouts then divide in
float64 by the same-row default numeraire. Saved replay uses the same
closeout binding, collateral calculation and XVA rendering. Only saved
replay checks the byte hashes of external cube files; source execution
binds the generated coordinates directly.

When requested, simulation publishes the two native transports as outputs
of the same generation. If cube filenames are omitted, XVA still runs and
neither transport is emitted. The explicit Python transport-only adapter
remains available. A refused paired run leaves the previous reports intact.

For signed depths, the native cashflow calculator uses the default valuation
date as the exclusive lower bound and the **next union-grid entry at the
same default-row ordinal** as the inclusive upper bound. It is not the
per-default closeout interval. As soon as a union-only node shifts the index,
these windows can be empty. Resolve coupons and principal on actual-date
fixing history at the accepted default row. Sum by actual leg before the
positive/negative split, convert using default-date FX, divide by the same-row
default numeraire and round once to float32. Depths two and three are the
resulting signed marks; never apply the same interval to the collateral ledger
instead of the existing payment-policy interpretation.

The opt-in `test_source_ccs_paired_actual_date_transport.py` runs the installed
CLI with no pre-existing outputs and compares both mark depths, time-zero
values and the nine supported XVA CSVs with fresh pinned ORE on identical
XML for both ActualDate and StickyDate. It checks the no-transport path independently, and confirms saved
replay carries forward the producer receipt for the generated pair. It also compares all native depth-four cells and reports for
BothPay, NonePay, WePay and TheyPay with nonzero signed principal flows.
A 25-week-grid holdout leaves the original three trades intact and witnesses
nonzero flows in all three trades, including coupons and FX resets.

## Directional and foreign collateral witness

The opt-in `test_source_ccs_paired_collateral.py` compares the ordinary CLI
and pinned ORE on the same three-trade, four-path ActualDate/BothPay book.
It checks every future settled VM cell against ORE's two-decimal account
trace, then compares NPV and the nine XVA reports (raw cube grouped by trade).
EUR thresholds/MTA and foreign USD/FedFunds are separate controlled changes
against EUR and USD zero-term controls. The USD nonzero-MTA case makes the
non-unit FX opening seed difference visible in the first future row; the
opening `ExpectedCollateral` column is not a settled account balance.
The directional EUR and high-MTA USD cases also exercise saved replay.
These witnesses do not extend StickyDate, IA, spreads, or other FX pairs.

## Native differential

Use the pinned ORE binary (source `bf423b2`) on the three-trade mixed
non-reset CCS, resetting CCS and EUR IRS active-CSA case. Change the source
simulation parameters to four paths, regular `242,1M`, `CloseOutLag=2W`, and
the selected `MporMode`. Use XVA `calculationType=NoLag`, the same MPOR mode
and explicit payment policy, CVA and own-credit DVA. Run native with the
simulation analytic active; in the replay copy only, switch it to inactive
and copy the native transport and the unmodified aggregation scenario file
to the selected output directory. Retain the in-memory native CSVs as the
oracle; no loader padding is needed for Ingot.

For nonzero signed-flow coverage, shorten both schedules of the non-reset
CCS to 14 March 2016. This moves the two opposing principal exchanges within
the native first bucket (7 March default, 21 March closeout). Run with
`storeFlows=Y` for all four ActualDate modes. In this native version the
cashflow calculator uses its union-grid indexing, not a generic contractual
look-forward over every default/closeout interval. The saved replay consumes
the supplied depths, whereas the one-pass source CLI generates them directly.
All four samples in the first bucket then contain both signs.

| Native transport check | CVA EUR | DVA EUR |
|---|---:|---:|
| ActualDate no stored flows, BothPay | 1,540.54 | 2,036.91 |
| StickyDate no stored flows, NonePay | 1,424.53 | 1,966.54 |
| ActualDate nonzero flows, BothPay | 1,278.84 | 1,792.34 |
| ActualDate nonzero flows, NonePay | 1,192.80 | 1,780.37 |
| ActualDate nonzero flows, WePay | 8,884.52 | 1,766.73 |
| ActualDate nonzero flows, TheyPay | 1,177.60 | 14,653.73 |

The opt-in `tests/integration/test_saved_ccs_nolag_cli.py` compares the nine
owned financial CSVs byte-for-byte, verifies input digests, and checks
fail-closed behaviour for a mismatched lag and StickyDate/BothPay. Set
`INGOT_CCS_NOLAG_BASE_ORACLE` to the directory containing the native
`ActualPairBoth/Examples/Case` and `StickyPairNone/Examples/Case` cases, and
`INGOT_CCS_NOLAG_FLOWS_ORACLE` to the one containing all four native
payment-mode case trees. Both include `Input` and the native `Output` files.

## Source XML binding

The source CCS XVA adapter binds the CSA filename under configured
`Setup/inputPath`, consistently with its market and portfolio source files.
A same-named file beside the entrypoint is not a fallback; missing configured
CSA input fails before publication. Inactive agreements never consume
`CSADetails` (absent, empty or legacy populated details are equivalent);
active agreements still require their strict supported economic fields.
`cva` and the CSA active flag use the finite pinned ORE boolean vocabulary.

The process CLI resolves relative Setup paths from the launch directory,
not the directory holding the XML. The same binding selects portfolio,
calendars, market inputs, CSA and publication locations for the ordinary
CCS and saved CCS routes. For example, from `run/`, invoke
`ingot ../config/ore.xml` with `inputPath=inputs` and
`outputPath=published/reports` to select `run/inputs` and
`run/published/reports`. Saved CCS cubes are read from the bound output
directory, not from a similarly named folder beside the XML. Keep
publication separate from source inputs. The older single-currency MPOR
sibling receipt and other unmigrated specialty routes explicitly reject
split launch-relative layouts. Path-only Python APIs retain their original
source-relative defaults.

An independent regular-grid inactive witness uses the three-trade
CPTY_A book with CVA and DVA. An inactive agreement's padded, absent and empty
details produce the same financial CSVs; the side-report CSA source uses the
same configured input directory and selected-file hash. Inactive adjustment
mapping must not supply collateral adjustment fields unless an active
collateral calculation actually selected them. This does not assert exact
regular-grid raw/net cube rounding parity with ORE.

### CSA identity and economic defaults

For paired CCS ordinary and saved XVA, an ID-only `NettingSetDetails` in a trade
envelope or netting definition takes precedence over the legacy flat
`NettingSetId`. The netting and report axes do not yet represent a qualified
legal key. If AgreementType, CallType, InitialMarginType, or LegalEntityId is
nonempty, Ingot refuses the request rather than falling back to another
agreement. This is intentionally stricter than native ORE's ordinary XVA
fallback for agreements not found by its flat grouping key.

An explicitly active CSA still needs a currency, a remuneration index and
eligible collateral currencies. Missing or empty optional economic terms now
take native defaults: bilateral; zero thresholds, minimum transfer amounts,
and remuneration spreads; 2W MPOR; 1D calls and posts; zero fixed independent
amount. The separately documented variable timing scope requires explicit
validated periods; no new collateral currency support follows from these defaults.
Nonempty malformed, non-finite or disallowed negative amounts are rejected.

The pinned native differential preserves NPV, exposure cubes and ordinary XVA
when the agreement is written in minimal or fully explicit form. The same
equivalence is tested within each engine's replay. The independent, existing
replay caveat is the collateral floor: on the four-path EUR BothPay witness,
pinned ORE ordinary and Ingot ordinary/replay report 42,820.93, while native
ORE replay reports 42,784.87. The published exposure cubes and all other
reported XVA fields, including CVA 1,540.54 and DVA 2,036.91, match. In pinned
ORE `bf423b2`, `loadAggregationScenarioData` reads two header lines where its
writer emits one (`cube_io.cpp:277,282`), discarding the first market datum.
The first EUR-EONIA fixing re-exports as zero instead of −0.00270964135;
the first floor increment falls by 36.0554, fully explaining the total.
The XML change neither emulates that native loader behaviour nor changes
any collateral calculation.

### Nonzero fixed IA and directional remuneration spreads

The bounded **EUR reporting / EUR daily cash CSA / ActualDate / 2W NoLag**
route accepts signed fixed independent amounts and directional remuneration
spreads. The existing ORE-coordinate account replay already applies the fixed
IA before the directional threshold and MTA decision (pinned native
`collatexposurehelper.cpp`, `creditSupportAmount`). The account accrues using
the rate minus the corresponding spread by the collateral balance's sign
(`collateralaccount.cpp`, `updateAccountBalance`). The independent COLVA and
floor increments use the actual settled balance, the default-date index and
numeraire, and the index day counter
(`nettedexposurecalculator.cpp`, COLVA/floor loop).

The native tests use directional EUR thresholds and MTAs and both collateral
balance signs. Compared with the zero-IA BothPay control (€3,196.64 CVA,
€3,168.49 DVA), +€175,000 IA under BothPay produces €1,471.04 CVA and
€8,303.42 DVA. −€225,000 IA under NonePay (stored signed payments) produces
€8,001.28 CVA and €124.00 DVA. Directional pay/receive spreads of 8%/3%
under WePay produce €3,204.60 CVA, €3,235.36 DVA, €254,871.12 COLVA and
€332,687.46 collateral floor. Combined +€175,000 IA and 1%/6%
pay/receive spreads under TheyPay produce €1,507.98 CVA, €8,296.01 DVA,
−€97,501.84 COLVA and −€16,722.22 collateral floor; the signed side
amounts are preserved.

Every pathwise VM cell is compared to the native trace at half-cent
precision, and report identities and XVA/NPV and exposure amounts are exact.
The directional-spread cumulative collateral-floor side report at
2021-12-06 differs by one final display unit (332523.7651 vs native
332523.7652). The test permits an absolute 0.0001 solely in that cumulative
floor cell; interval amounts and all other columns remain exact.
Ingot's saved-cube consumer must reproduce Ingot's ordinary report bytes
exactly. The separate native saved-cube process was not rerun for this witness.
Other currencies, StickyDate and stored-default-date (nonpaired) modes
with IA/spreads remain outside this bounded extension.

### Variable MPOR and weekly margin schedules

Two independent ordinary CLI witnesses (pinned ORE `bf423b2`, 242 monthly
valuation dates, four paths, seed 137, EUR cash, zero thresholds/MTA/IA/spreads):

| CloseOutLag and CSA MPOR | Call / Post | Cashflows | CVA | DVA |
|---|---|---|---:|---:|
| 1W | 1W / 1W | WePay | 9,558.46 | 2,902.52 |
| 3W | 1W / 2W | NonePay | 1,050.49 | 3,017.97 |

All nine financial reports and NPV match native (raw cube compared by row,
not trade ordering); 968 settled VM cells per case match to the native log
cent, both ordinary and replay of Ingot's own transport. Replay using native
producer cubes also matches the nine ordinary native reports. Changing the
call/post schedule to daily on the same saved marks produces a materially
different VM path; changing only the CSA MPOR is refused without replacing
the previous reports or input transports.

The weekly case exposes an event-ordering edge: a NoLag call at the last
margin event is still pending until the next account update. If no update
occurs before the account closes, ORE discards the pending call and retains
the accrued account amount at the final eligible history date. Eagerly
settling it zeroed the 2022-02-07 profile row and incorrectly reduced CVA by
22.43 and DVA by 15.77. The account now uses the same queue for immediate and
future transfers. The checked-in native timing record binds all modified XML
hashes and selected path/date VM and profile coordinates; it runs without
the native executable in ordinary CI. The live oracle checks every VM cell.
