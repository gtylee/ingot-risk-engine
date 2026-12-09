# ORE-source CCS primal and physical frozen-model differentiation

The optional CPU Torch implementation shares the existing CCS contractual
cashflow and fixing/reset schedule with NumPy. It works on source-selected
ORE moving-tenor conditional curves, not newly inferred models. Contracts
include fixed or resetting foreign notionals, independently selected
projection/discount roles, observed and pseudo fixings, and principal
exchanges. Source provenance and the original scenario identity are retained.

Two distinct operations are provided:

- `price_torch_ccs_lgm_marks(bindings, market)`: primal path marks on the
  original calibrated source market, returned in the existing typed NumPy
  report contract. It does not pretend to differentiate source calibration.
- `OreFrozenShiftPlan` and `evaluate_frozen_ccs_graph_block`: explicit
  physical-risk graph for the CCS partition. One additive **continuous-zero
  parallel shift** per selected physical source curve reference (aliased
  discount/projection roles share that leaf) and one positive **modeled
  domestic-per-foreign FX spot level** per factor. Neither is a raw market
  quote axis. Rate and FX parameters, correlations, IR stochastic states,
  observed historical fixings and static credit inputs are frozen. Model-curve shifts
  enter FX drift and domestic numeraire as well as conditional discount
  ratios; projection-only shifts affect forward-rate lookups.

The plan identity also binds an exact receipt of the ordered scenario-array
bytes and moving-curve role geometry. ScenarioPaths owns immutable float64
bytes and exposes fresh zero-copy NumPy views, so changing a returned view's
write flag or shape cannot change the path owner. At plan construction the
moving source recipes, physical tenor spans, interpolation knots and supported
civil clock/extrapolation policies are validated and frozen once. Existing
plans do not read live mutable QuantLib curve values or cached recipe arrays;
a subsequent plan rejects source roles that differ from the original run's
event discount or sampled grid receipt. This preserves the original physical
risk definition even if a caller later recalibrates its live market.

The graph returns raw/deflated trade marks, netting-set profiles, NPV and
static unsecured CVA/DVA endpoint contributions. Slabs use the complete
source path count as denominator; caller recombines endpoint contributions
before reporting. The graph does not round to the native float32 cube.
Differentiation at exposure kinks needs a separate policy. This is **not**
active collateral/MPOR AAD, PFE AAD, raw quote sensitivities or differentiation
of recalibrated LGM parameters. A CCS-only subset is not the full mixed
84-swap portfolio, and its XVA must not be added to an unrelated
standalone subset to imply legal netting. The common graph can instead mix
graph-bearing path marks before netting under a separately validated plan.

## Independent evidence

The opt-in integration tests stage the unchanged pinned native source and
new five-currency 84-swap book (60 local IRS, 24 CCS), 243 dates, 16 identical
source Sobol paths and five legal netting sets. They compare the CCS subset
against fresh native ORE deflated cube marks and NumPy, and compare risk
against independently rebuilt QuantLib zero-spread term structures with
fresh native NumPy common-random-number paths and the same fitted model.

In the initial proof, 93,312 CCS raw marks differed by at most
`7.45e-9` between Torch and NumPy; 92,952 native-publication cells agreed
within one float32 ULP and decimal report rounding. Graph aggregate CCS NPV
was 98,467.47594529204 (exact NumPy equality) and CVA 4,524.160076050901
(within 1.82e-12). Finest-step absolute derivative discrepancies were
0.001994/0.0000855 (NPV/CVA) for the domestic zero shift,
0.000553/0.000000773 for an independent projection zero shift, and
0.000546/0.000000388 for a modeled FX level. These are derivatives in
physical factor units, not basis-point P&L. The coarser bump approached
exposure kinks; both bump sizes are checked against the fine local slope.

```bash
INGOT_NATIVE_ORACLE=1 pytest -q tests/integration/novel_multicurrency/test_ccs_frozen_aad.py
```

The optional CPU Torch backend and separate pinned native executable/source
must be available for this proof. It performs no native ORE calculation
during production graph evaluation.
