# Native Python pricing

INGOT exposes a native, in-memory pricing entrypoint. Callers provide
contractual terms, curve nodes, fixing history, and explicit discount and
projection role bindings as typed Python values.

The initial native valuation lane prices portfolios of fixed and registered
term-IBOR swaps. It supports USD and GBP through the registered index and
calendar conventions. Each swap's legs must be in the reporting currency for
this initial deterministic lane. SwapLeg includes explicit schedule direction,
stub dates, end-of-month rule, payment lag and payment calendar.

The returned AnalyticsResult contains NativePricingResult trade NPVs and
cashflows plus selected market curve identities and role bindings. It contains
no QuantLib handles and requires no output directory. Set
AnalyticsSelection(cashflows=False) to return only trade valuations. Scenario,
calibration, exposure, XVA, and sensitivity options are represented in the
request and raise UnsupportedAnalyticsError until their shared orchestration
is integrated. ModelConfiguration stores ordered, explicit LGM rate and FX
factors, correlation, measure, clock, and model discount curve bindings for
that later scenario lane.

Run the complete example from the repository root:

    python examples/native_python_pricing.py

The curves in that example are explicitly supplied sample nodes, not market
data. The public DatedCurve contract accepts dated discount factors now.
It uses LogLinearDiscount interpolation and requires the caller to select
extrapolation behavior.
Quote-driven native recipes should be added when their instrument conventions
can be supplied independently of ORE selectors; ORE-shaped recipes currently
remain in the XML adapter.

Runnable example: examples/native_python_pricing.py.
