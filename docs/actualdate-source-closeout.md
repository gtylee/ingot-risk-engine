# ActualDate source closeout and paid flows

The source-facing closeout adapter resolves an omitted MPOR flow mode using
ORE's source defaults: `BothPay` for `ActualDate` and `NonePay` for
`StickyDate`. `StickyDate` still rejects every mode other than `NonePay`.
Under `ActualDate/BothPay`, payment rows remain present in the signed source
ledger for provenance, but no separate gap amount is added. The adapter does
not need a numeraire observation on a payment date for `BothPay`; other
ActualDate modes still require those dates to accumulate selected flows.

## Focused verification

`tests/unit/scenario_pricing/test_ccs_lgm_path_pricing.py` uses an ordinary
source term-swap book with a paid coupon between default and closeout. The
test routes priced marks and signed payments through the same ledger and VM
kernel, checks a non-zero frozen VM amount, verifies the `BothPay` gap is
empty, and reverses the trade and opening VM sign to confirm closeout exposure
sign reversal on the same scenario paths. The payment is off the scenario
numeraire grid, which is valid for `BothPay` because the gap is suppressed.

The pinned native producer/consumer pair was also run from a temporary copy of
`Examples/ExposureWithCollateral/Input` at ORE `bf423b2b`. Its grid contains a
payment-bearing ActualDate interval: default 2016-03-04, payment 2016-03-07,
closeout 2016-03-18. The consumer omits `MporMode` and
`MporCashFlowMode`, so ORE resolves `ActualDate/BothPay`. Running the actual
public `python -m ingot` producer and consumer on a fresh copy of the same
source inputs completed core analytics and generated the comparison reports.

For `CPTY_A`, candidate and native CVA/DVA matched at reported cents
(€14,631.75 / €24,385.14). Across 291 netting profile rows, maximum absolute
differences were €0.02 EPE, €0.12 ENE, €0.50 PFE, and €0.11 expected
collateral. The XVA `CollateralFloor` residual was €0.12; this is the known
native loader discrepancy documented in `ore-mpor-cli.md`. The source request
does not publish a future closeout mark cube, so this pair does not establish
pathwise native closeout-mark parity or a separate settled-VM path comparison.

The classic `xvaSensitivity` source gate and its 48 output groups were left
unchanged. Scenario-repriced closeout under a bumped market was not compared
in this pass; this remains a separate parity gate.
