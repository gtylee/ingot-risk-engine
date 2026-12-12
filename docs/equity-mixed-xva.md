# Equity forward and European option XVA in a mixed book

Run the ordinary, self-contained ORE XML below. INGOT does not invoke or read
output from ORE at runtime:

```bash
# Work on a copy since both engines publish into Output.
cp -R tests/fixtures/ore_equity_mixed_xva /tmp/ingot-equity-mixed
cd /tmp/ingot-equity-mixed
python -m ingot Input/ore.xml
```

The example nets a short USD equity forward, a long USD cash-settled European
call with a separate premium, a local fixed/fixed swap and a deliverable FX
forward in one inactive CSA. One exact joint Sobol stream supplies interest
rates, FX, the foreign equity spot and the reporting numeraire. The equity
forecast, dividend and payment curves are separately bound. Trades are valued
in their own currency, converted once to the reporting currency, then netted
and deflated on the shared grid.

The pinned native Engine oracle uses the same source XML, external to INGOT.
Here the foreign equity drift includes the signed FX/equity covariance term.
Flipping this correlation alone does not change today's prices or cashflows;
the expected future loss changes, giving EUR 43.93 CVA at +0.55 and EUR 43.59
at −0.55. Both runs reconcile 768 scenario rows, including curve nodes, and
the net EPE, ENE, PFE and XVA reports at native report precision. The cube
comparison uses the frozen EUR 0.001 tolerance for float32 storage and CSV
rounding. A separate fresh native test changes put/call direction, position,
notional, expiry, premium, carry and dividend inputs.

This is an **inactive-CSA CVA slice**, not all equity XVA. It requires a single
foreign equity, two currencies with same-day FX spot, fixed exact LGM/FX/equity
model parameters, one reporting currency shared by NPV, simulation and XVA,
static flat Black volatility and flat source dividend yield,
and a forward-variance equity market. No active margin, MPOR, DVA, FVA,
equity volatility or dividend simulation, model calibration, equity swaps,
cross-currency swaps or exotic/quanto contracts are covered. The covariance
term of the joint model is not a claim of support for quanto products.

To replay the stored oracle, run:

```bash
pytest -q tests/integration/test_equity_mixed_xva_original_cli.py
```

Set `INGOT_NATIVE_ORACLE=1` and `INGOT_ORE_EXECUTABLE` to the executable
pinned in `tests/oracle_records/equity_mixed_xva/manifest.json` to reproduce
both native source controls and the independent holdout.
