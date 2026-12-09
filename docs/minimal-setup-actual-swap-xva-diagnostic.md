# Original MinimalSetup swap: bounded INGOT path/XVA diagnostic

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

From the INGOT checkout with QuantLib 1.44 installed, set `ORE_SOURCE_ROOT` and `REFERENCE_SOURCE_ROOT` to the exact reviewed native and historical reference checkouts. Run:

```bash
PYTHONPATH=src python -m ingot.adapters.scenario_inputs.minimal_setup_xva \
  "$ORE_SOURCE_ROOT/Examples/MinimalSetup/Input" \
  "$REFERENCE_SOURCE_ROOT/Examples/MinimalSetup/Input" \
  --paths 512 --seed 42 --run-id minimal-source-512
```

This selects the unchanged original `Swap_20y`, original pricing engine,
`simulation.xml` and inactive-CSA `netting.xml`. The ordinary fixed/at-par
EURIBOR-6M NPV is EUR **1,335.21417664428**, agreeing with the recorded
ordinary `npv.csv` (EUR 1,335.214177 when rounded). The 81 original 6M
observation dates are constructed with the source joint EUR/GBP calendar;
contractual fixing, accrual and payment events are added to the process grid.
At a fixing the raw index rate is locked, the signed payment is moved to a
separate ledger, and the mark is ex-dividend on its payment date. The
portfolio cube holds ordinary and simulation t0 views separately.

INGOT calibrates the EUR and GBP LGM rate models independently to the eleven
source normal-swaption targets for each currency. The common simulation clock
is ACT/365F, while the source EUR zero quotes and ORE calibration conventions
use ACT/360. The source GBP 1Y direct-zero curve's log-linear extrapolation is
declared through the 40.5Y observation horizon without changing its
calibration-date discounts. The FX driver uses six Gaussian sigma buckets
fitted to the source EUR/GBP ATM Black option premiums, whose source quote is
**0.129775**. The observed six-target FX price residual maximum is
`2.22e-16` per GBP; the fit is
**not** a fitted ORE CrossCcyLGM FX sigma. The source EUR/GBP IR correlation
is 0.3; both IR/FX correlations are zero. Paths use
INGOT's seeded PCG64 Gaussian stream, not the original Sobol Brownian bridge
stream or ORE process grid.

The diagnostic binds source BANK and CPTY_A survival/recovery curves, EUR1D
funding roles, CPTY_A netting, inactive CSA and zero MPOR. It applies the EUR
bank-account deflator once to exposure and closeout. It computes CVA, DVA,
FCA and FBA with typed identities; the source borrowing and lending curves
equal the EUR OIS curve, so this selected source gives **FVA=0**. The source
`ore.xml` requests CVA; DVA/FVA values are labelled extra diagnostics by the
runner. It emits only computed JSON metrics, never original ORE report files.

The existing recorded ORE `xva.csv` lists CVA EUR 19,538.43 and DVA EUR
24,467.79, but these are **not** acceptance comparators for this run: the
ORE model uses ACT/360/proRata calibration, its own CrossCcyLGM FX sigma, Sobol
Brownian bridge paths and native report conventions. The bounded check is
ordinary t0 NPV, source quotes and schedules, zero-volatility paid-gain
identity, seeded replay, per-date cum-dividend martingale within five
standard errors, and independently summed credit endpoints. The full
multicurrency original analytics gate remains open.

For a reproducible INGOT run with 512 PCG64 paths, seed 42 and the command
above, the computed CVA was EUR **21,020.4644068**, DVA EUR
**24,321.6790359**, and FVA zero. The numerical differences from the
recorded ORE CVA/DVA are respectively **+1,482.0344068** and
**-146.1109641** EUR. They are diagnostic differences across distinct
models, path counts and random streams, not pricing residuals or parity gates.
The independently repriced EUR and GBP swaption target residual maxima were
`7.86e-15` and `1.43e-13` unit prices.
