# Exact-event multi-currency swap composition

The native local-swap path compiler supports indexed term and simple compounded
overnight floating legs selected by a named projection curve. The caller
owns all currency, curve, fixing, schedule and convention roles. Named index
conventions not in the built-in ORE-compatible subset are explicit
`IndexOverrideSpec` declarations in `MarketInputs.index_conventions`.

For example the ten-currency test uses CAD, USD, EUR, GBP, CHF, JPY, AUD, NZD,
SGD and HKD. It checks ten term IRSs and ten compounded OISs against independently
constructed QuantLib coupons. Legacy benchmark names are illustrative
historical contracts, not a recommendation to use discontinued benchmarks.

A resolved CCS book can be combined with local swaps and deliverable FX
forwards without running a separate simulation or changing their legal netting:

```python
from ingot.native_ccs_scenarios import (
    NativeCcsComposition, run_native_ccs_composition,
)

composition = NativeCcsComposition(
    request=local_swap_and_fx_request,
    book=resolved_ccs_book,
    fx_value_dates=contractual_future_fx_value_dates,
    observed_fx_fixings=historical_and_today_fx_fixings,
)
paths, exposure, xva = run_native_ccs_composition(composition=composition)
```

The CCS book contains coupons and signed principal exchanges with either fixed
or reset notionals. Explicit FX quote orientation identifies the rate, not
the notional; differing trades can share one fixing. A foreign/foreign rate
is the ratio of two reporting-currency rates on the **same path and date**.
For the native exact-event route, the future fixing is published at its
contractual fixing event and then frozen. FX forward forecasts use the
spot-start relation with explicit value dates. At zero lag the reset uses
that path's spot on its fixing date. Historical/today FX fixes are supplied,
not invented. Indexed term rates use independent named-index geometry.

The returned signed marks are combined before taking positive and negative
exposures by each legal netting set. There is one shared path identity, one
reporting-currency numeraire and one static credit configuration. For
collateral integration the request's observation dates must include the
additional call, settlement and closeout events; `composition.assignments`
gives the full legal trade-to-netting-set mapping.

**Scope:** this is a resolved-contract API, not a new raw CCS builder, new AAD
or new incremental analytics coverage. It does not imply ORE monthly
FixingManager path-by-path parity: that existing source route forecasts
interval fixings on the next update date and uses its own spot settlement
conventions. The new exact-event route uses native spot-start FX carry, not
the ORE spot-settlement-index carry. It accepts term/fixed CCS coupons, not
overnight CCS coupons. Static CVA/DVA are supported; no automatic XVA calibration
or credit dependence is claimed. The supplied market curves and model factors
must cover every currency and all projected index dates.
