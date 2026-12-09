# Bermudan swaption repricing and statistical loss surrogates

This is a research benchmark, not an approved production VaR approximation.
It uses the existing `price_bermudan_swaption` physical Bermudan GSR /
Gaussian1d nonstandard swaption engine, at its existing 64 integration points.
"Exact" here means a full valuation at that fixed financial model and numerical
resolution, not an exact analytic solution or agreement with every ORE model.

## Contract, market and comparator

Three synthetic EURIBOR6M positions:

- Long payer 1Y into 5Y, 4 exercise rights, EUR 1m face, 2.6% strike.
- Long receiver 2Y into 7Y, 4 rights, EUR 1.3m initial face amortising to
  30%, 3% strike, 0.1% exercise penalty on eligible coupon face.
- Short payer 1Y into 3Y, 3 rights, EUR 650k face, 3.2% strike, 0.07% penalty.

Discount and projection curves are distinct. Four physical scenario factors
move continuously compounded dated zero nodes (parallel and slope),
projection basis, and positive GSR sigma. The sigma changes are explicit
scenario assumptions, **not** raw swaption volatility quote rebuilding or
model recalibration. Reversion remains 0.03. Scenarios are synthetic P
shocks, with 6 deliberate joint stresses in each holdout.

The exact comparator independently constructs QuantLib nonstandard swaps,
Bermudan/rebated exercise and GSR model once, relinks curve handles and changes
the sigma quote for each market. It prices every scenario, never reads a
saved oracle. Its first 20 source-controlled probe rows (including 6 stresses
and a repeated base) match fresh INGOT valuation bitwise on this platform.
Caching only avoids setup; integration dominates.

The proxy is anchored at the exact base. Portfolio loss equals base PV minus
scenario PV, with signed trade PVs aggregated before risk. The FD delta (8
central bump marks) is not AAD. Quadratic and cubic candidates fit only
nonlinear residuals while preserving that local derivative. Training and
calibration use separate seeded 256-row draws; neither sees holdout values.
A 99% finite-sample absolute residual order statistic supplies an indicative
band, not simultaneous hard bounds. Out-of-envelope rows (training
coordinate maxima or radial extent exceeded) must be repriced exactly;
another 5% of held-out rows may be selected by the existing statistical rank
refiner. This envelope is a simple guard, not complete distributional support.

## Actual 2,000-row pilot

QL 1.44, NumPy 2.1.1; one serial Python process on the same Mac. Full exact
cached comparator: **40.966 s**. Quadratic/cubic fit: **10.724 s** each
(including 256 training + 256 calibration + 8 central finite-difference
valuations). Repricing budget: 140/2,000 rows (40 mandatory + 100 adaptive).
Each candidate/confidence independently repriced its selected rows.

| Candidate | RMSE (EUR) | VaR99 error | ES99 error | VaR99.9 error | ES99.9 error | Warm refinement |
|---|---:|---:|---:|---:|---:|---:|
| FD delta | 14,443 | 9,258 | 6,977 | 5,174 | 3,570 | 2.86–2.89 s |
| Anchored quadratic | 2,400 | 0 | 0 | 0 | 0 | 2.83 s |
| Anchored cubic | 1,200 | 0 | 0 | 0 | 0 | 2.85 s |

Exact 99% VaR / ES EUR 19,909.76 / 22,795.23; exact 99.9% VaR / ES
EUR 25,107.84 / 26,778.12. Quadratic and cubic selected every true tail row
(they happened to recover full empirical tail values on this fixed sample).
Both remain **statistical_estimate_only**, not certified. Warm speedup ~14.5x;
cold speedup ~3.0x including fit, at each confidence (not combined two-tail
workload). A zero observed tail error is not a guarantee on unseen samples.

The engine's optional Naive probability diagnostic demonstrates genuinely
different model exercise regions: long payer first-exercise probability shifts
from 17.6% at base to ~0% in the first rates-down stress and 98.8% in the
rates-up stress. Long receiver first exercise increases to 99.3% in
rates-down. These are model diagnostics, not observed borrower/exerciser
behaviour or real-world exercise forecasts.

Raw 2k receipt: [benchmark-results/bermudan-proxy-2k.json](benchmark-results/bermudan-proxy-2k.json).

## Independent 10,000-row holdout

The same three predeclared candidates were evaluated on a larger, differently
seeded holdout, with the same independent 256-row training and 256-row
calibration folds. The exact cached comparator priced all 30,000 option
marks in **203.658 s**. Repeat fit time for quadratic/cubic was **10.625 s**.
The total budget was 655/10,000 (155 training-envelope exceptions plus 500
ranked rows).

| Candidate | RMSE (EUR) | VaR99 error | ES99 error | VaR99.9 error | ES99.9 error | Warm refinement |
|---|---:|---:|---:|---:|---:|---:|
| FD delta | 14,159 | 8,428 | 7,037 | 4,890 | 3,713 | 13.34 s |
| Anchored quadratic | 2,235 | 0 | 0 | 0 | 0 | 13.58–13.63 s |
| Anchored cubic | 1,148 | 0 | 0 | 0 | 0 | 13.54–13.67 s |

Full empirical reference, 99% VaR / ES: EUR 20,692.86 / 23,068.45;
99.9% VaR / ES: EUR 25,939.16 / 27,211.81. Both nonlinear candidates
recovered all four risk values exactly, selected every actual tail row, and
took around 15x less valuation wall time warm or 8.4x less including a cold
fit. These ratios are per confidence level and exclude shared source setup.
The delta-only model **fails** even when true tail recall is 100% at 99.9%:
remaining falsely high proxy losses still contaminate global ranks.

The quadratic residual band was contradicted by 24 exactly repriced rows
at each confidence; cubic by 38/39. Neither result is certified: the exact
reference proves agreement only on this specific holdout. A separate
128-row independent full fallback priced every positive-weight row and
returned the exact reference certificate (VaR / ES EUR 18,259.91 /
23,378.77), demonstrating the default assurance boundary.

**Recommendation:** quadratic is adequate for this synthetic fixed-model
four-factor test; larger cubic complexity improves overall RMSE without
improving the observed tail result. Do not carry this conclusion directly to
a fresh product book, fitted raw-volatility calibration, correlated historical
shocks, many tenors/factors or more complex notice/exercise terms. Re-run
independent tail gates and compare against the fastest exact route for each.

Raw 10k receipt: [benchmark-results/bermudan-proxy-10k.json](benchmark-results/bermudan-proxy-10k.json).
The 10k receipt includes all source fold SHA-256 digests and full fallback
probe. The 2k receipt predates these supplementary diagnostic fields; its
pricing and fitting recipe is unchanged.

Reproduce in a development environment with QuantLib and NumPy:

```sh
PYTHONPATH=src python scripts/benchmark_bermudan_proxy.py --sizes 2000 10000 --output /tmp/bermudan-proxy.json
```
