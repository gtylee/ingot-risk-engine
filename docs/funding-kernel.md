# Standalone funding kernel

`ingot.funding.calculate_funding` computes a synthetic, discrete funding adjustment. It does not read raw ORE funding calibration, call the pricing engine, or combine funding with CVA/DVA. Inputs are signed **raw** base-currency marks and normalized path numeraires on the same ordered scenario identity and date grid. Both input arrays carry explicit identity arguments, checked for exact equality with the calculation identity.

The OIS, borrowing and lending roles accept either a `ContinuousCurveView` or a `ModelClockCurveView`. The latter exposes a shared ACT/365F model clock while `discount_date` retains the original source curve's dated discount factors. Funding differences always query those **dated** factors; model time is used only for interval lengths when a spread is supplied. The result carries three `FundingCurveRole` records with the representation, source identity, model identity, source clock and model clock for the OIS, borrowing and lending roles. A spread side records its OIS source/model identity with representation `spread_over_ois`. Matching the reference date, model clock and date-to-time map is mandatory; the borrowing and lending roles remain separate even when their curves happen to be equal.

For path `p` and date `i`, form `V⁺ = max(V[p,i]/N[p,i], 0)` and `V⁻ = max(-V[p,i]/N[p,i], 0)`, then average each separately over paths. The numeraire division is the sole present-value deflation. The output exposure profiles are already deflated, and the kernel does not multiply another discount factor. Netting and collateral adjustments must be supplied in the signed marks upstream if they are wanted; this module does not implement either.

For interval `(i-1,i]`, the ORE-style funding differential is

`Δᵇᵢ = Pᵇ(i-1)/Pᵇ(i) - Pᴼᴵˢ(i-1)/Pᴼᴵˢ(i)` for borrowing, and the same expression with the lending curve for `Δˡᵢ`. A continuous annual spread `sᵢ` over OIS is an alternative representation: `Δᵢ = [Pᴼᴵˢ(i-1)/Pᴼᴵˢ(i)] × expm1(sᵢ Δtᵢ)`. The separate borrow and lend side each require exactly one curve or spread series. `Δt` uses the OIS curve's declared date clock. All three curves must use the scenario clock and reference date, and funding curve date-to-time mappings must agree with OIS at every input date.

`FCAᵢ = Sᶜ(i-1) Sᵒ(i-1) E[V⁺ᵢ] Δᵇᵢ` and `FBAᵢ = Sᶜ(i-1) Sᵒ(i-1) E[V⁻ᵢ] Δˡᵢ`. `FVA = Σ FCAᵢ + Σ FBAᵢ`. These are signed base-currency present-value amounts. FCA is positive for a borrowing curve above OIS. FBA preserves ORE's signed lending differential, so it is negative for lending below OIS. No recovery factor enters funding.

The `joint` survival mode matches ORE's default FBA/FCA. `counterparty` removes own survival and matches `exOwnSP`; `none` removes both and matches `exAllSP`. Survival is taken at the **start** of each interval, exposure at the **end**. The standalone kernel requires both survival curves even when a variant does not use one, so absent credit data cannot silently become an asserted zero adjustment. A zero survival after the initial date removes subsequent intervals, not the first interval.

## Source and scope

Pinned ORE `bf423b2bfe863914618ff8062a28c58038a0d0ab`: `OREAnalytics/orea/aggregation/xvacalculator.cpp` (funding curve ratios and survival variants) and `staticcreditxvacalculator.cpp` (start survival times end EPE/ENE). Pinned PythonORE `e2dff507c`: `src/pythonore/compute/irs_xva_utils.py` uses the same discount-ratio increments and `src/pythonore/runtime/runtime_impl.py` reports the three survival variants. These source inspections establish the selected discrete convention; the synthetic tests do not establish full native ORE parity.

Run `PYTHONPATH=src /private/tmp/pythonore-venv/bin/python -m pytest -q tests/unit/funding`. The two-interval, two-path test checks every intermediate exposure and FCA/FBA amount against hand-computed values to `1e-12`. A second test builds a shared model-clock view from the raw EUR market fixture, retains its ACT/360 source discounts at original dates, applies independent synthetic borrowing/lending spreads, and checks both signed adjustments and the zero-spread limit against direct calculations.
