# Pinned Exposure EUR curve prerequisites

This bounded closure reads the original Exposure `curveconfig.xml`, `conventions.xml`, and `market_20160205.txt` from PythonORE commit `e2dff507ce68d30a8f23aa067f4a7112270bf635`. Whole-file SHA-256 digests, ordered quote keys, curve names, discount dependencies, XML convention fields, and valuation date are checked before bootstrap. No ORE executable or saved curve output is used.

EUR1D is built from one EONIA overnight deposit and 31 EONIA OIS quotes. The source specifies two-day OIS spot lag, ACT/360 fixed accrual, annual fixed frequency, following adjustment, one-day payment lag and backward schedule generation. Its `RateCutoff=1` XML field is not used by native ORE's `YieldCurve::addOISs` at source commit `bf423b2bfe863914618ff8062a28c58038a0d0ab`; the QuantLib helper therefore uses zero lockout. EUR1D discount factors use log-linear interpolation and ACT/365F.

EUR3M is built from four Euribor deposits, eight three-month FRAs and 15 annual fixed versus quarterly Euribor swaps. The fixed leg uses TARGET, modified following and 30/360; its floating leg uses ACT/360. The swaps discount on EUR1D and project on EUR3M. The XML omits EUR3M interpolation fields; native ORE `yieldcurveconfig.cpp` supplies discount/log-linear/ACT365 defaults.

The QuantLib bootstrap runs in a fresh process with at-par coupon mode and private index history keys. It returns fixed-node curves, so parent-process evaluation date, coupon mode and historical fixings cannot alter the result. Independent calculations reprice all 59 quotes from dated deposit accruals and OIS, FRA and swap cashflow schedules within `6e-12`; all pillar dates are separately checked. The largest helper residual observed is `5.24e-12`.

These are prerequisites for a later `USD-IN-EUR` collateralized discount curve. They do not build the cross-currency curve, select USD trade discounting under EUR collateral, or close Exposure XVA.
