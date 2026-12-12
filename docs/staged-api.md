# Staged product API

The public staged entry point supports single-currency native LGM swaps with
term or supported compounded overnight coupons, and one European equity
option. Swap preparation uses the same cashflow book compiler, named discount
and projection roles, and exact event-grid construction as ordinary
`run(AnalyticsRequest)`. Simulation generates one scenario market. The
valuation step consumes that market and returns signed marks and paid coupons
before any exposure aggregation. Supplied LGM states must match the prepared
grid, model, curves, currency and convention identity; `value` never draws
paths.

For payments, `value` captures the undiscounted coupon amounts from the same
pricing pass that produces the marks. Future floating coupons lock their
amount on the final fixing date, fully fixed but unpaid coupons use the
already-known history, and amounts enter the ledger on the payment date.
Ordinary `run(AnalyticsRequest)` returns marks without building this ledger.

```python
from ingot import EPE, ENE, PFE, prepare, simulate, value, exposure

plan = prepare(request=analytics_request)
scenarios = simulate(plan=plan, observation_dates=analytics_request.scenario.observation_dates)
valuations = value(plan=plan, scenarios=scenarios)
profiles = exposure(valuations=valuations, measures=(EPE(), ENE(), PFE()))
```

For a European option, pass caller-supplied log-spot states with explicit path
identity. The selected market date must equal the option market's as-of date.
The staged route invokes the product capability for conditional Black values
and analytic log-spot delta; it does not generate equity paths.

```python
from ingot import EquityLogSpotStates, prepare, value, state_coordinate_delta
from ingot.scenario_identity import ScenarioIdentity
import numpy as np

states = EquityLogSpotStates(date=option_request.context.asof,
    log_spots=np.log([95.0, 100.0, 105.0]),
    identity=ScenarioIdentity("equity-scenarios", "GBP", "GBP", "EQUITY_LOG_SPOT",
        option_request.context.asof, "ACT/365F", (0, 1, 2)))
plan = prepare(request=option_request)
valuations = value(plan=plan, scenarios=states)
delta = state_coordinate_delta(plan=plan, scenarios=states,
    date=states.date, path_id=states.identity.path_ids[1])
```

`paid_cashflow_ledger(valuations=..., netting_set=...)` preserves signed
scenario paid amounts and path identity for gap accumulation. For paired VM
and frozen-VM closeout, provide `PairedCollateralRequest` with explicit CSA,
margin schedule, closeout schedule and accumulated gap cashflows; both the
collateral ledger and closeout consume the same raw mark cube. Gap accumulation
factors and their policy ID remain caller-supplied, so no rate or accumulation
rule is inferred.

`state_coordinate_delta` uses central finite difference `dPV/dx_t` for a swap
LGM state coordinate. That is distinct from market quote AAD. For European
equity options, the product capability returns analytic `dPV/d(log spot)`.
DigitalCV PFE and other product handlers remain outside this staged slice and
fail closed.

The existing `run(ExposureRequest)` keeps its IID/importance-sampling route,
RNG streams and result contract. This staged API uses the ordinary native
Sobol bridge route, so corresponding `run(AnalyticsRequest)` scenarios retain
identical draws.
