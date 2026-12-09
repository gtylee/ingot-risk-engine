# Cached exact nonlinear bond risk versus a research proxy

**Decision:** exact batched repricing is the default wherever it is economically
competitive. For the finite-resolution callable and convertible lattices in
this study, selective exact repricing can still save work after a materially
faster exact baseline has been established. The proxy is research only, not
a production pricing adapter or a guaranteed VaR/ES algorithm. For an exact
required answer, fund the full empirical reference.

## Compared workloads

The benchmark uses synthetic single-as-of P-measure scenarios with equal
weights. All prices are computed from the same contractual and physical
market inputs. The existing public INGOT product functions rebuild a market
and instrument each time. The independent cached lane constructs the raw
QuantLib instrument directly once, then updates the market and actually
recalculates its lattice for each scenario. It does not cache a scenario
price or exercise policy. The cache controls compare public and direct QL
values before selecting a method, including alternating adverse shocks and
a return to the original market. No native ORE executable or historical
oracle marks are used.

| Source book | Actual physical coordinates and fixed conventions |
|---|---|
| EUR single callable | Selected reference continuous flat zero rate, a 50 bp standard-unit shift. Hull–White mean reversion .03, volatility .01, 96 tree steps; one par call. The fixture has a second unused income curve; both selected reference and income NPV dependencies are the reference curve. |
| GBP single convertible | Shared risk-free/discount flat zero rate (50 bp), observed equity spot (8% relative), explicit flat equity vol (15% relative), issuer spread (20% relative); 128-step European CRR convertible, fixed dividend yield. |
| GBP three convertibles | Three distinct issues with different maturity, redemption-conversion ratios, issuer spreads, volatilities and signed holdings; shared rate and spot, coherent relative shift to the three explicit vol quotes, independently shocked issuer spreads. 256 steps each. |
| EUR three callables | Nonflat reference curve with four explicit 1/3/5/10-year built-rate nodes (50 bp standard unit each), distinct coupon/maturity dates, mixed calls and puts on eight separately scheduled dates, long and short holdings. Frozen 256-step Hull–White models. |

Training and calibration are separate 128-row samples (seeds 15 and 16);
holdout uses seed 17, with one explicit adverse stress appended. The 2,000-
and 10,000-row holdouts are a nested expansion of the same heldback stream,
not independent statistical trials. The model is a derivative-free anchored
linear/quadratic polynomial fit. There is no callable or convertible AAD.
A 99% marginal absolute-residual calibration is computed on exact calibration
prices only. Mandatory out-of-training-support rows are repriced exactly,
followed by another 5% budget per requested confidence. The second confidence
may reuse actual, previously selected exact valuations from the **same**
batch; it never looks up the full holdout oracle. Results report the union
of exact calls.

## Timing and numerical evidence

Measured on the local Apple-silicon CPU, single serial process, Python
QuantLib 1.44, NumPy 2.1.1, December 9, 2026. Timings are individual
observations, not statistical latency guarantees. Public rebuild time is
pricing only. Cached exact includes both 99% and 99.9% empirical risk
reductions. Proxy cost includes prediction, mandatory and ranked exact
prices, both confidence levels and reduction; cold additionally includes
training/calibration prices on the fastest valid cached lane. Source and
cached instrument setup are separate, common costs, with native libraries
already loaded. A separate fresh Python process imported QuantLib in 0.030s; this one-off library startup is not in the per-book table. No cross-day fit reuse was assumed.

| Book | Scenarios | Public rebuild | Cached exact (both tails) | Market transfer / native price seconds | Fit | Partial both tails | Unique exact | Fit + partial speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Callable (96) | 2,000 | 3.334s | 1.829s | 0.022 / 1.801 | 0.234s | 0.141s | 140 (7.0%) | 4.9× |
| Callable (96) | 10,000 | 16.644s | 9.058s | 0.112 / 8.931 | 0.234s | 0.747s | 721 (7.2%) | 9.2× |
| Convertible (128) | 2,000 | 0.469s | 0.100s | 0.007 / 0.088 | 0.013s | 0.027s | 254 (12.7%) | 2.5× |
| Convertible (128) | 10,000 | 2.324s | 0.495s | 0.034 / 0.448 | 0.013s | 0.158s | 1,195 (11.9%) | 2.9× |
| 3 convertibles (256) | 2,000 | 1.787s | 0.651s | 0.020 / 0.625 | 0.083s | 0.119s | 315 (15.8%) | 3.2× |
| 3 convertibles (256) | 10,000 | 8.696s | 3.242s | 0.101 / 3.127 | 0.083s | 0.601s | 1,537 (15.4%) | 4.7× |
| 3 callables (256) | 2,000 | 4.976s (128/2000 rows) | 70.789s | 0.079 / 70.700 | 9.094s | 8.802s | 248 (12.4%) | 4.0× |

## Exact fallback and price validation

All 60,000 direct cached/public trade valuations in the first three books match within 3.26e-9 currency units (the single callable is bitwise exact). The three-callable run has 6,000 actual cached QL trade valuations; 128 independently rebuilt heldback rows (384 trades) including stress, plus 61 independent source-control rows, match bitwise. No all-row public-rebuild runtime is inferred for that expensive book. Both Hull–White cache variants passed the controls; the selected relinked model is authorized only by these scoped results, not a general guarantee for arbitrary relinked Vasicek/Hull–White state or lifecycle models.

| Book | Scenarios | Fully funded exact fallback (both tails) |
|---|---:|---:|
| Callable (96) | 2,000 | 1.817s, all 2,000 exact |
| Callable (96) | 10,000 | 9.142s, all 10,000 exact |
| Convertible (128) | 2,000 | 0.105s, all 2,000 exact |
| Convertible (128) | 10,000 | 0.509s, all 10,000 exact |
| 3 convertibles (256) | 2,000 | 0.657s, all 2,000 exact |
| 3 convertibles (256) | 10,000 | 3.224s, all 10,000 exact |
| 3 callables (256) | 2,000 | Not duplicated; measured full exact pricing 70.783s |

Every measured funded fallback completed all positive-mass rows and returned the full exact weighted reference. In contrast, every budgeted partial result in this exercise reproduced both actual heldback VaR and ES values and found 100% of the actual tail IDs, **but none was certified**. The three-convertible 10,000-row empirical nonstress residual coverage was only 97.68% despite nominal 99%; the lattice proxy is not a guaranteed envelope. For the three-callable stress, the pure proxy estimated EUR 65,639 loss versus actual EUR 23,605, making mandatory exact stress pricing essential. Full exact remains the answer when guaranteed sample risk is needed.

## Source setup and finite lattice resolution

Common source/setup costs below are separately measured, with native libraries already loaded. They do not include the independent cache validation experiment itself. Cache/fit is tied to the same physical as-of, source identities and contractual book; it is not a promise of automatic reuse across new market dates or portfolios.

| Book | Source prep seconds | Fresh cache bind seconds | Validated exact mode | Controls |
|---|---:|---:|---|---:|
| Callable (96) | 0.0001 | 0.0001 | relink_model | 55 |
| Convertible (128) | 0.0006 | 0.0001 | observable_quotes | 61 |
| 3 convertibles (256) | 0.0019 | 0.0004 | observable_quotes | 65 |
| 3 callables (256) | 0.0002 | 0.0003 | relink_model | 61 |

The exactness claim is within the selected finite grid. Doubling the numerical resolution on three actual controls (base, half-standard first-rate move, adverse stress) changed the following prices. These are not convergence estimates or adjusted market marks.

| Book | Steps | Max trade difference (local currency) | Max portfolio difference |
|---|---:|---:|---:|
| Callable (96) | 96 → 192 | 24.45 | 24.45 |
| Convertible (128) | 128 → 256 | 1,245.40 | 1,245.40 |
| 3 convertibles (256) | 256 → 512 | 606.62 | 689.94 |
| 3 callables (256) | 256 → 512 | 16.77 | 24.59 |

Separate focused tests additionally use a near-par callable with nearly deterministic volatility, rate moves on both sides of the coupon yield, and convertible initial-spot conversion/redemption parity controls. Repeated original states after adverse shocks must return the same values.

## Reproduce

The harness and independent cached instrument fixture are in [benchmark_cached_bond_risk.py](../scripts/benchmark_cached_bond_risk.py) and [_cached_bond_reference.py](../scripts/_cached_bond_reference.py). Benchmark implementation commit: `68f225f8bb777cf84766e57d9f8774df68d847f3`. Use a clean development environment with the project's QuantLib and NumPy dependencies. No Torch is required. Set the thread-related environment variables before invoking Python.

```sh
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for case in callable convertible convertible-multi; do
  python scripts/benchmark_cached_bond_risk.py --case "$case" \
    --sizes 2000 10000 --output "/tmp/cached-$case.json"
done
python scripts/benchmark_cached_bond_risk.py --case callable-multi \
  --sizes 2000 --public-sample 128 --skip-fallback \
  --output /tmp/cached-callable-multi.json
python -m pytest tests/unit/market_risk/test_cached_bond_research.py -q
```

The complete measured receipts carry actual raw-source identities, scenario digests, fit coefficients, calibration diagnostics, exact and statistical tail values, timing decomposition and cache parity checks:

- [Callable (96) receipt](market-risk-research-receipts/cached-callable.json)
- [Convertible (128) receipt](market-risk-research-receipts/cached-convertible.json)
- [3 convertibles (256) receipt](market-risk-research-receipts/cached-convertible-multi.json)
- [3 callables (256) receipt](market-risk-research-receipts/cached-callable-multi.json)
