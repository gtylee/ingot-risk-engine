# Frozen native evidence for extended paired MPOR

The always-on `test_paired_mpor_extended_frozen_native.py` lane checks
sparse independent native results against the ordinary XML CLI and saved
replay. It supplements the [opening/reset/maturity goldens](paired-mpor-native-golden.md)
and the separate full native differential tests; it does not replace them.

`tests/oracle_records/paired_mpor_extended.json` binds the exact raw XML
bytes and shared public market/curve/fixing/engine data already staged in CI.
Twenty-one distinct additional XML files, including their original formatting, are stored under
`tests/fixtures/paired_mpor_extended_golden/`; identical files reuse the
existing paired fixtures. No generated cubes, scenario inputs or market
reports are supplied as case inputs. The report record consists of selected
coordinates and full summary XVA/NPV rows (677 total recorded rows), not complete native outputs.

All eleven cases were executed independently by the pinned ORE binary
at source revision `bf423b2bfe863914618ff8062a28c58038a0d0ab`,
SHA-256 `4a41fe08895fed4868107e225119b29e47e6af86c71512071d363ca6d84e53c4`,
on 30 December 2026. The shared raw corpus is byte-identical to the published
ancestor referenced by the original fixture manifest. Re-running the opt-in
native check requires that *exact* executable hash and stages the same XML.

| Cases | Bounded witness |
| --- | --- |
| Three multi-net cases | 2W NoLag daily EUR cash; signed WePay 32x25W with active/inactive different obligors and two active different obligors (reversed CSA definitions); StickyDate NonePay 242 monthly nodes with two active legal sets on the same obligor. |
| Four IA/spread cases | Single bilateral active daily EUR cash CSA, 2W ActualDate, directional EUR thresholds and MTA; signed ±IA and directional spreads including combined IA/spreads; all four payment modes. |
| Three paired mixed option cases | One active EUR cash agreement over EUR term cap, floor and USD IRS; ActualDate BothPay and StickyDate NonePay depth two; long single-strike ActualDate NonePay depth four. |
| Signed short option refusal | Same source family; native negative short-floor t0 but positive signed receipt depth. Ordinary CLI refuses while preserving prior XVA; optional independent native refresh supplies the paired transports to exercise the saved-replay refusal as well. |

The frozen positive cases preserve netting-set identities, report row counts,
selected date/path/depth cells, opening and last active/next maturity profiles,
and representative collateral and COLVA/floor rows. In particular, the
signed WePay controls witness opposing flows and distinguish legal sets
instead of collapsing them by counterparty. The signed-long option fixture
checks both option and hedge flow marks. Deliberately misassigning one
verified raw cube cell to another legal set, changing the spread COLVA
amount, or reversing one signed long option cell fails the ordinary CI
assertions.

Numerical tolerances are intentionally narrow. The two cube files' selected
`Value` cells are native float32 display values (one ULP plus one four-decimal
display unit for nonzero values; exact zero). Summary and profile witnesses
use the native strings, including the documented four ARM Basel half-cent
cells (only 347985.12/347985.13 at those exact coordinates), and the only
permitted spread-side cumulative floor difference is 332523.7651/332523.7652
at 2021-12-06. These are existing bounded compiler/display exceptions.
The saved CLI must preserve both of its own producer transports and
republish the compared financial rows; it returns the existing incomplete
supplemental-report status. Pinned ORE's uncorrected native reader drops the
first scenario observation, so the ordinary native record, not that flawed
native replay, is the comparison target. The live multi-net replay test
continues to diagnose the header defect separately.

These cases are selected witnesses, not all-date account trace coverage
or all combinations of CSA terms. In particular, the original five-case
live multi-net differential and the all-path VM tests remain opt-in,
along with the broader mixed-option cashflow and cube differential.
The frozen lane makes no claim about general compound legal identities,
crossed extended timing/IA/spreads across multiple agreements, other
collateral currencies or short/collar signed-flow semantics.

With staged public raw sources, run:

```sh
python -m pytest -q tests/integration/test_paired_mpor_extended_frozen_native.py
```

Native refresh tests skip without an explicit `INGOT_STANDALONE_CCS_ORE_BIN`;
setting it to the pinned executable also enables all native comparisons.
