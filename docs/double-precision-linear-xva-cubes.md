# Double-precision cubes for ordinary linear XVA

For an existing supported ordinary XML run, opt in under the active
`xva` analytic:

```xml
<Parameter name="useDoublePrecisionCubes">Y</Parameter>
```

INGOT keeps the once-numeraire-deflated trade marks, net cubes, and EPE/ENE
used for reporting and credit integration in binary64. The sparse scenario
cube records `usesDblPrc : true` and serializes with 17 significant digits,
so its values round-trip without another cast. Human-readable raw and net
CSV reports still use ORE's four decimal places, and the existing exposure
and XVA report formatting is unchanged. Aggregation scenario data does not
change. Omitting the flag or setting it to `N` retains the original
binary32 source-cube behavior.

The option is bounded to the ordinary NumPy linear LGM route for already
supported local fixed, term-rate, and overnight swaps and deliverable FX
forwards with inactive CSAs, no paired closeout, Symmetric calculation, and
no allocation. Existing named credit and funding settings still apply,
including the ordinary term-swap and FX-forward scope for one-sided
funding. The simulation and NPV bases (including native Setup fallbacks)
must match the XVA reporting base. The flag does not enable active collateral, MPOR,
CCS, nonlinear products, sensitivity, stored flows, exercise values, credit
states or survival cubes. NPV overlay, external or partial scenarios, and
AMC/AMC-CG simulation are also outside this route.

On the tagged synthetic mixed rates/FX holdout, the worst prior
single-precision cell differed by EUR 0.50: the underlying repricers were
on opposite sides of a binary32 midpoint. The corresponding binary64
values differed by approximately EUR 0.000078. All six XVA rows and six
trade/net exposure files matched native ORE at their report precision in
that tagged comparison. This is not a change to the original single-
precision holdout verdict or a claim of bitwise cross-engine equality.
