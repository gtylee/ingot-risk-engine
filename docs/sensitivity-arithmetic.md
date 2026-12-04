# Sensitivity arithmetic

`ingot.sensitivity.bump_and_reprice` is a pure bump and reprice kernel. The caller
provides factor keys, base values, shift specifications, and a pricing callback
that accepts a read only mapping. It does not construct markets or scenarios.

Factor scenarios run in supplied shift order: base, each up and down, then
joint up scenarios for requested cross pairs in factor order. Inputs are copied;
the callback receives a read only snapshot for each scenario.

For actual positive bump `h`, target reporting bump `t`, base value `B`, up `U`,
and down `D`, reported delta P&L is `(U-B)t/h` (forward), `(B-D)t/h`
(backward), or `(U-D)t/(2h)` (central). Reported gamma P&L is
`(U-2B+D)(t/h)²` for every scheme. The derivative fields divide those P&L
numbers by `t` and `t²`, respectively. Gamma P&L is the full curvature
contribution under this convention; a Taylor approximation uses half of it.

For factors 1 and 2, cross gamma P&L uses the explicit joint up price:
`(U12-U1-U2+B)(t1/h1)(t2/h2)`. It is a one sided inclusion exclusion
calculation, matching the pinned ORE sensitivity cube arithmetic. It is not a
four corner central difference.

Absolute shifts use `size` as `h`. Relative shifts use `base_value * size`;
they require a positive base value. `target_size` is always an **absolute**
reporting bump and defaults to `h`. Zero bumps, asymmetric up/down bumps,
nonfinite numbers, unsupported schemes, and duplicate cross pairs are rejected.
The kernel computes both up and down even for forward or backward delta because
gamma always uses both. Pricing callbacks must be deterministic and free of
external mutation; only their scenario mappings are protected by the kernel.

Reference: `OREAnalytics/orea/cube/sensitivitycube.cpp` at native Engine
commit `bf423b2bf`, `delta()`/`gamma()`/`crossGamma()`.
