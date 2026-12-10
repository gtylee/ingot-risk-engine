# Staged swap API

The public staged entry point resolves a native single currency LGM swap plan,
simulates one dated scenario market, values exact signed swap marks and paid
coupons, then aggregates exposure. `value` accepts an already built
`LgmScenarioMarket`; it never invokes a generator. Supplied states must carry
the exact prepared grid, model, curves, currency and convention identity.

```python
from ingot import EPE, ENE, PFE, prepare, simulate, value, exposure

plan = prepare(request=analytics_request)
scenarios = simulate(plan=plan, observation_dates=analytics_request.scenario.observation_dates)
valuations = value(plan=plan, scenarios=scenarios)
profiles = exposure(valuations=valuations, measures=(EPE(), ENE(), PFE()))
```

`paid_cashflow_ledger(valuations=..., netting_set=...)` preserves signed
scenario paid amounts and path identity for gap accumulation. For paired VM
and frozen-VM closeout, provide `PairedCollateralRequest` with explicit CSA,
margin schedule, closeout schedule and accumulated gap cashflows; both the
collateral ledger and closeout consume the same raw mark cube. Gap accumulation
factors and their policy ID remain caller-supplied, so no rate or accumulation
rule is inferred.

`state_coordinate_delta(plan=..., scenarios=..., date=..., path_id=...)`
returns a central finite-difference derivative `dPV/dx_t` for the selected LGM
state coordinate. It is not a market quote AAD sensitivity. DigitalCV PFE and
non-swap product handlers are outside this first staged slice and fail closed.

The existing `run(ExposureRequest)` keeps its IID/importance-sampling route,
RNG streams and result contract. This staged API uses the ordinary native
Sobol bridge route, so corresponding `run(AnalyticsRequest)` scenarios retain
identical draws.
