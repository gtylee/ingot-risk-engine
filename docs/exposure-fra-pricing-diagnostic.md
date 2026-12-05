# Original Exposure FRA pricing diagnostic

The unchanged `Examples/Exposure/Input/ore_fra.xml` source at ORE `bf423b2b` has four trades. The standalone diagnostic consumes its pinned source files, builds the previously accepted EUR1D/EUR6M and USD1D market curves, and produces 61 signed dated cashflows and EUR NPVs. It does not execute the `curves`, `simulation`, or `xva` analytics requested by the original run and does not write ORE reports.

Run with the local checkout and QuantLib 1.44 environment:

```sh
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python -m ingot.products.exposure_fra_pricing /Users/gordonlee/Documents/Engine/Examples/Exposure/Input/ore_fra.xml
```

The FRA uses the source `QuantExt::IborFraCoupon` convention: six-month indexed Euribor fixing, the actual contractual accrual to the adjusted 2035 end date, payment at the 2016 start date, and settlement amount `N(F-K)tau/(1+F tau)`. An independently constructed QuantLib indexed coupon reproduces that amount to `1e-8`. The averaged overnight coupons use `AverageONIndexedCouponPricer`'s default Takada calculation, `log(P(start)/P(end))/tau + spread`, with the source 3M schedule. The fixed leg uses a 6M schedule and 30/360. The combined swap NPV equals its two separately listed legs within `1e-7` EUR; the independent forward/log-ratio checks have maximum residual `2.1e-15`.

Current deterministic diagnostic NPVs in EUR are `fra1=-1,375,389.0754839038`, `averageOIS=-1,226,917.798567396`, `averageOIS1=4,132,709.5998224122`, and `averageOIS2=-5,359,627.398389808`. The repository's recorded initial exposure values differ by EUR `22,276`, `1,889`, `1,723`, and `166` respectively (signed differences in that order). Those figures are **not a like-for-like NPV oracle**: pinned `exposurecalculator.cpp` sets initial EPE/ENE from the simulation cube's `getT0()`, while `cubeNpvOverlay` defaults to false and this run does not request it. No recorded original ordinary `npv.csv` for this case was found. The comparison is diagnostic only; native deterministic parity is **not** claimed.

For USD cashflows the source spot is `FX/RATE/EUR/USD = 1.132337` (USD per EUR), so the selected EUR base conversion is its reciprocal. The shared Exposure market role now requires that spot even for a portfolio without an FX trade. The cap/floor diagnostic likewise binds the spot for USD local cashflows. Its EUR/USD ATM volatility is a separately typed, seven-pillar source market object; it is not a cap/floor volatility or an FX-option pricing engine.

Full original acceptance still needs the complete 37-column curves report and market-calibration output, `simulation.xml`'s 81-by-3M grid with 1000 Sobol Brownian bridge paths and five-currency calibrated cross-asset model, then `netting.xml`'s CPTY_A inactive-CSA set, `Default/USD/CPTY_A_SR_USD`, scenario cube files, and CVA aggregation. The ordinary 11-example gate remains blocked at the original active-analytic boundary.
