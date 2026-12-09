# Exact stress repricing for nonlinear securities

This is a same-as-of pricing layer, not an XVA path model or a market
calibration engine. It binds an actual native portfolio to its selected
market, compiles physical stress factors and reruns the native engines at
each feasible absolute market state. The output is signed money, not a
per-100 clean price.

## Supported products and stress coordinates

| Product | Engine | Physical risk factors |
|---|---|---|
| Callable or puttable fixed bond | QuantLib Hull–White / G2 tree | Built dated continuous zero-rate nodes, explicit security discount spread, short-rate model volatility coefficient(s) |
| Convertible fixed-coupon bond | QuantLib Tsiveriotis–Fernandes CRR | Flat risk-free and dividend yield curve levels, selected equity spot/Black vol point, issuer credit spread |
| European equity option | Native exact Black valuation | Selected equity spot and Black point, discount/forecast/dividend dated curves |
| Reporting denomination | Configured direct reporting FX quote | One independently shockable oriented spot per foreign currency |

The convertible engine uses **constant coefficients**. Its discount and
equity risk-free roles must be the same physical curve, and its selected
dividend curve must also be explicitly flat. A single flat-level factor
changes all of a selected flat curve's knots together, including for other
products sharing that curve. This is different from independently moving
every curve pillar. Nonflat convertible input is rejected rather than
flattened silently.

A model coefficient is not a market swaption volatility quote or calibrated
parameter response. Callable mean reversion, G2 correlation, exercise
schedule, and tree step counts remain the supplied values; the separately
labelled short-rate volatility coefficients may be stressed. Equity
volatility points are exact selected quotes, not an inferred smile. Issuer
spread is the TF coefficient, not a hazard curve. Negative ordinary bond
security discounts may be legal; TF issuer spread is nonnegative. Product
constructors enforce their exact parameter bounds.

## Source and fidelity

`prepare_nonlinear_stress_market` takes the typed native portfolio, valuation
context, dated market inputs, configuration, selected product markets and
reporting FX. It validates the actual unshocked native valuation first. It
authenticates the portfolio economics, market source and physical
coordinate definitions with an immutable plan identity. A separate
fidelity ID binds the configured numerical lattice steps and runtime.

`prepared.plan.evaluate_trades(levels)` gives ordered, signed local monetary
NPVs and reporting FX/NPVs. Local values are priced through the native
`run(AnalyticsRequest(...))` entry point, grouped by actual local currency,
then converted once. No duplicate valuation model or country-specific
pricing assumptions enter the bridge. All unchanged dated knots retain
their original exact discount-factor bits.

Use `search_nonlinear_stress_candidates(domain, prepared=..., candidates=...)`
for authenticated exact ranking of supplied feasible candidate states. The
portfolio loss is base reporting NPV minus stressed reporting NPV. This
does **not** prove the global maximum loss over all feasible movements.

## Example and evidence

Run:

```bash
python examples/native_nonlinear_stress.py
```

The synthetic book contains a EUR long Hull–White callable, EUR short G2
puttable, two opposing GBP convertible holdings, and a GBP short European
equity put sharing the convertible's exact spot/volatility point. Its 14
physical factors include a genuine EUR curve twist and shared flat GBP
risk-free and dividend levels.

| Scenario | Standard fidelity GBP NPV | Fine fidelity GBP NPV |
|---|---:|---:|
| Base | 180,231.24 | 180,302.30 |
| Equity −50%, credit +300 bp, vol +50%, EUR twist, FX +20% | 79,094.44 | 79,121.68 |
| Loss (same downside stress) | 101,136.80 | 101,180.63 |

Standard/fine time steps are HW 200/400, G2 80/160, TF/CRR 512/1024.
The fine run changes the loss by £43.83 (0.043%). This illustrates numerical
fidelity on this synthetic portfolio; it is not a universal tree error
bound. Focused tests independently construct fresh QuantLib instruments
for all positions, at both fidelities and both severe stresses, and verify
signed source and reporting NPVs. Base and zero stress match the unchanged
native pricing result exactly.

## Deliberate boundaries

No quote recalibration, volatility surface rebuilding, Bermudan swaption
pricing, mixed linear/nonlinear bridge, stochastic credit dynamics, or
scenario-path XVA. No support for arbitrary nonflat TF/CRR curves, hidden
quanto adjustments or unrelated FX quote graphs. No use of the batched
linear repricer for unsupported nonlinear products, no fitted prices, no
global search guarantee. Tree cost remains a measured expense, so search
budgets and independent fine-fidelity confirmation matter.
