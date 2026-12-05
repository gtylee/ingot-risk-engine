# Domestic measure multicurrency Gaussian kernel

`domestic_transition` returns conditional moments, without drawing paths or pricing products. Time is measured on one declared model clock for both curves. FX is domestic currency per unit of foreign currency. The Brownian driver order is domestic LGM, foreign LGM, FX; the returned vector order is `(x_d(b), x_f(b), J_d, J_f, Z_X)`.

Under the domestic bank account, with `a_i=alpha_i/scaling_i`, `H_i` the LGM bond loading, and `v` the FX volatility,

```text
dx_d = -H_d a_d² dt + a_d dW_d
dx_f = (-H_f a_f² - rho_fX a_f v) dt + a_f dW_f
J_i = integral r_i dt
log(S_b/S_a) = J_d - J_f - Q_55/2 + Z_X.
```

The innovation covariance is the integral of `K(u) R K(u)^T`, where the five rows of `K` are `a_d`, `a_f`, `a_d[H_d(b)-H_d(u)]`, `a_f[H_f(b)-H_f(u)]`, and `v`, each in its corresponding Brownian column. The implementation splits at the union of both alpha schedules, both kappa schedules, and FX volatility knots. It evaluates the resulting exponential integrals analytically, including zero kappa limits. Singular covariance matrices use their positive eigenspace without diagonal jitter.

The conditional integrated rate means use the source discount curves and LGM bond identity. The foreign mean includes `-Cov(J_f,Z_X)`, which is required by the domestic measure change. `H'=scaling*exp(-integral kappa)`, `y=H'(x+H*zeta)`, and `sigma_HW=H' alpha/scaling` provide deterministic coordinates for comparison with Hull–White conventions; LGM alpha is not itself Hull–White sigma.

This is the **domestic bank account measure**. The default ORE LGM measure is different, so equality of raw state paths or prices is not claimed. No sampling, product pricing, scenario API wiring, or native ORE parity is included in this kernel.

The independent unit tests compare every joint covariance entry with high order Gaussian quadrature on nonaligned knots, check means and covariance semigroup composition, domestic and converted foreign bond martingales, the foreign account log martingale, zero volatility, singular rank, and disjoint interval support.
