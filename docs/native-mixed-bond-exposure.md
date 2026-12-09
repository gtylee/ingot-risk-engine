# Cash holdings, financing and derivative XVA on one native scenario grid

**The question:** can bonds, swaps, FX forwards, bond forwards and repos share
one scenario market without confusing an investment holding with a
contractual counterparty obligation?

Yes, within the explicit native LGM scope below. The separate
`run_mixed_asset_lgm(MixedAssetLgmRequest(...))` function values supported
positions in one reporting currency on one exact-event simulation grid. It
does not widen the ordinary `run(AnalyticsRequest(...))` dispatcher.
This financing request retains its independently reviewed standard-index
term-coupon scope. The separate [configured-index and overnight swap-only
path](native-overnight-paths.md) is not automatically enabled for cash bonds
or financing. A custom index registry or embedded bond/repo index override
is rejected; a term-only coupon ledger cannot silently drop daily
overnight contributions.

Run the [cash-holding example](../examples/native_mixed_bond_xva.py), then
the [mixed financing example](../examples/native_mixed_financing_xva.py):

```bash
python examples/native_mixed_bond_xva.py
python examples/native_mixed_financing_xva.py
```

Both use constructed 2016-dated GBP/USD market data, not current LIBOR quotes.
Neither requires XML, a native ORE executable, or external input files.

## 1. Four useful views of the same market

| View | Positions included | What it means |
| --- | --- | --- |
| Signed investment holdings | Cash bonds explicitly assigned to a sleeve | Value distribution of owned or short securities, not counterparty XVA |
| Ordinary derivative XVA | Local swaps and deliverable FX forwards | Static credit adjustments of the original derivative-only book |
| Contractual financing XVA | Ordinary derivatives plus explicitly assigned bond forwards and repos | Static uncollateralized exposure of the contractual book using the selected financing mark conventions |
| Optional source-envelope validation | Contractual book (or ordinary derivatives if no financing) plus explicitly assigned envelope bonds | Hypothetical source grouping for validation, not contractual counterparty XVA |

These views overlap by design. They are **not four additive charges**.
The ordinary derivative XVA is retained as a comparator when the contractual
book is widened. A sleeve is outside all three credit views. An envelope
holding appears only in the explicitly labelled envelope comparator.

### Cash holdings: declare the economic purpose

Each top-level cash bond must have exactly one `BondExposureAttribution`:

| Purpose | Required attribution |
| --- | --- |
| `holding_sleeve` | Trade ID, sleeve ID and provenance; no counterparty or netting set |
| `ore_envelope_validation` | Trade ID, explicit source counterparty, netting set and provenance; no sleeve |
| `contractual_counterparty` | Rejected: an owned cash bond is not itself a financing contract |

When a repo includes a security leg, all top-level cash bonds must also
declare distinct `security_position_id` lot identifiers. A security or
issuer ID is not a counterparty ID, and an issue ID is not a position lot.

In the holding example, the USD investment security is
`Synthetic-Issuer-U-01`; the GBP short security assigned to a hypothetical
envelope is `Synthetic-Issuer-G-02`. The swap and FX forward have the
explicit contractual counterparty `Dealer-A` and net `Dealer-A-unsecured`.
The GBP short uses a different hypothetical source counterpart/net:
`Source-Report-CPTY` / `Source-Report-Net`. None of these assignments is
inferred from a security identifier.

```python
from ingot import BondExposureAttribution

attribution = BondExposureAttribution(
    trade_id="USD-investment-holding",
    purpose="holding_sleeve",
    sleeve_id="investment-book",
    provenance="explicit owned position",
    security_position_id="investment-lot-1",
)
```

### Financing contracts: choose the mark basis explicitly

Each outer `BondForwardContract` or `BondRepoContract` needs one
`FinancingExposureAttribution` carrying its trade ID, counterparty, netting
set, agreement ID, provenance and closeout basis. These are the accepted
basis names:

| Basis | Supported economic mark |
| --- | --- |
| `forward_cash_payoff` | Bond-forward contractual value and, at contractual maturity, a signed local payable/receivable; same-day physical settlement uses the same payoff-value convention |
| `repo_cash_only_unsecured` | Already funded interest/principal stream only; requires `include_security_leg=False` |
| `repo_cash_plus_security_ore_termination` | Signed remaining cash stream plus opposite-signed underlying bond PV until repayment; requires `include_security_leg=True` and an explicit retained-security lot ID |

The last basis follows ORE-style termination of the included-security mark.
It is **not** a claim that the repo's enforceable GMRA closeout or collateral
risk is implemented. The cash-only basis is not a secured repo exposure
calculation. No haircut is inferred; the supplied cash principal reflects the
actual financing amount.

```python
from ingot import FinancingExposureAttribution, CrossProductNettingAttestation

forward_attribution = FinancingExposureAttribution(
    trade_id="USD-bond-forward",
    counterparty="Dealer-A",
    netting_set="Dealer-A-unsecured",
    agreement_id="Dealer-A-bond-forward-agreement",
    provenance="synthetic cross-product agreement",
    closeout_basis="forward_cash_payoff",
    allow_frozen_cash_receivable=True,
)

attestation = CrossProductNettingAttestation(
    netting_set="Dealer-A-unsecured",
    counterparty="Dealer-A",
    financing_agreement_ids=(
        "Dealer-A-bond-forward-agreement",
        "Dealer-A-cash-funding-agreement",
    ),
    provenance="explicit synthetic agreement to net both financing contracts "
               "with the dealer's ordinary derivatives",
)
```

The caller must provide a matching attestation when a net combines
financing with ordinary derivatives, multiple financing agreements, or
different financing mark bases. It must cover exactly the relevant net,
counterparty and financing agreement IDs; merely giving two trades the same
netting-set string is insufficient. An agreement ID cannot belong to
multiple counterparties. The software validates this typed declaration,
**not the legal enforceability** of an agreement. The example's
attestations are synthetic.

Distinct lots of the same issue are allowed. A duplicated retained-security
lot in separate holdings or repos is rejected. Nested bonds are valuation
inputs to their outer financing trades, not separately attributed holdings.

### Credit coverage is deliberate

- `derivative_credit` must cover **exactly** the ordinary derivative nets
  and counterparties. It is absent if there are no such trades.
- When financing is present, `contractual_credit` must cover exactly the
  combined derivative/financing nets and counterparties, preserving the
  original derivative credit rows unchanged.
- `envelope_credit` is permitted only when envelope bonds have explicitly
  been assigned. It independently covers the contractual book (if financing
  is present) or ordinary derivatives, plus those envelope holdings.
- Extra, omitted or mismatched credit assignments are rejected, rather than
  using a security's issuer or another net's hazard curve as a default.

## 2. Event dates and curve roles

The scenario has one domestic LGM numeraire and a shared rate state per
modeled currency. Physical discount, projection and selected financing curves
are identified explicitly. Forward security/reference, income/carry and
payoff-discount curves may be different curves in the same local currency;
their deterministic basis moves with that currency's common stochastic
state. Repos bind the income/funding curve, the reference curve when a
security leg is included, and the named financing projection for indexed
cash coupons. No extra random factors are invented for these distinct
curve roles.

The common exact-event grid includes the observation dates, live derivative
and holding payments, floating coupon fixings and actual financing events.
A future underlying security payment used merely to value a financing
position extends its selected curve query horizon, not the scenario grid.

**Bond forward.** Let F denote contractual maturity, and S the payoff date.
Before F, the positive-quantity fixed or zero-coupon underlying's strictly
post-F reference-discounted payments are carried using its income curve.
The specified strike, direction and clean/dirty accrued-at-delivery convention
determine the local forward payoff. Any live compensation payment is a
separate signed cashflow. The result retains the realized payoff vector
at F, even when same-day ex-payment marks are already zero. The marks after
payoff are zero.

For an explicitly opted-in delayed **cash** settlement, the amount fixes at F
and is carried to S as a frozen local receivable/payable: it is discounted
using the selected payoff curve and converted using current path FX. This
does not re-evaluate the bond or its strike after F. Delayed physical
delivery is unsupported; already expired forward contracts are rejected.
The frozen cash convention is explicitly native, not an asserted ORE
stochastic settlement equivalence.

**Repo.** An established cash leg has interest payments and exactly one
remaining final principal repayment. At each valuation date strictly before
adjusted repayment R, the cash-only mark is the signed PV of those remaining
payments. With the security-inclusive mark basis, add the opposite-signed
full remaining underlying bond PV, not merely its payments through R.
At R and afterward, both component marks and the whole repo mark are zero.
Security payments beyond R can still affect the earlier security PV, but
are not extra repo payoff events. This is a termination mark convention,
not a manufactured security return payment or a haircut/margin ledger.

All financing mark amounts are built in local-currency terms, then converted
to reporting currency once. The common XVA calculation divides raw marks
by the reporting numeraire once and integrates deflated exposure against
static survival decrements.

## 3. What the examples produce

The original cash-holding example uses 256 paths, 19 effective dates, two
rate factors and one FX factor. All values are GBP.

| Output | Value |
| --- | ---: |
| Ordinary dealer CVA / DVA | 227.86 / 410.54 |
| USD investment holding initial signed mark | 355,289.48 |
| GBP source-envelope holding initial signed mark | −96,631.78 |
| Source-envelope comparator: dealer CVA / DVA | 227.86 / 410.54 |
| Source-envelope comparator: hypothetical source net CVA / DVA | 0.00 / 2,208.61 |

The mixed financing example adds a USD delayed-cash bond forward, a USD
cash-only repo in the dealer net, and a USD included-security repo in a
separate dealer net. With the same seed, 256 paths and the enlarged
25-date union grid, its executed output is:

| View | Net | CVA (GBP) | DVA (GBP) |
| --- | --- | ---: | ---: |
| Ordinary | Dealer-A-unsecured | 255.12 | 454.37 |
| Contractual | Dealer-A-unsecured | 42.62 | 2,804.64 |
| Contractual | Repo-Dealer-separate | 694.49 | 0.00 |
| Hypothetical envelope | Dealer-A-unsecured | 42.62 | 2,804.64 |
| Hypothetical envelope | Repo-Dealer-separate | 694.49 | 0.00 |
| Hypothetical envelope | Source-Report-Net | 0.00 | 2,208.58 |

The original standalone book and enlarged book have different grids; the
ordinary figures therefore differ slightly. To compare the effect of adding
products without changing the simulation, the example reruns the original
book on the enlarged **frozen union grid**. It asserts bitwise equality of
all ordinary derivative marks and unchanged ordinary XVA.

The financing initial marks are GBP 7,091.29 (bond forward), −154,346.96
(cash repo) and 26,214.18 (included-security repo). The bond-forward payoff
fixes 6 February 2017 and settles 13 February; its simulated mean local
USD payoff is 9,795.87. Both repos repay 5 September 2017; the included
repo's initial local USD cash and security components are −218,720.33 and
256,711.89 respectively. The example verifies that the repo and forward
marks terminate, and independently recalculates contractual EPE, ENE,
nearest-order-statistic PFE and survival-integrated CVA/DVA from netted
raw/deflated cubes.

The envelope-only DVA measures the explicit hypothetical grouping of the
short holding. It is **not** issuer-default valuation, a real financing
credit benefit, or part of contractual XVA. The original holding example
increases the investment sleeve's position tenfold on an unchanged scenario
grid and checks that both its credit calculations remain identical.

These are executed synthetic INGOT results, not fresh native ORE comparison
figures.

## 4. Read the result and audit the evidence

- `paths` is the shared scenario, with exact event dates, path IDs and
  source-bound curve/model fingerprints.
- `bond_marks` and `financing_marks` contain signed, raw reporting-currency
  remaining-payment PVs in `[trade, path, date]` order. Nested securities
  are not duplicate trade records.
- `holding_sleeves` contains signed sums, means and linear 5th, 50th and
  95th percentiles. These signed quantiles are not nonnegative PFE or a
  physical-measure market-risk VaR forecast.
- `derivative_exposure` and `derivative_xva` are ordinary derivative-only
  results. They are absent in a financing/holding-only book.
- `contractual_exposure` and `contractual_xva` exist when financing
  trades are explicitly assigned; read `contractual_scope` to understand
  the selected, uncollateralized mark convention.
- `envelope_exposure` and `envelope_xva` exist only with explicit
  envelope holdings; read `envelope_scope` before using the figures.
- `forward_payoff_receipts` retain the actual fixing and payment dates,
  immutable signed local payoff vector, separate compensation, selected
  payoff discount curve fingerprint, and the frozen discount vectors
  between F and S where applicable. Independent receipt digests bind the
  plan/payoff even on same-day ex-payment dates.
- `repo_mark_receipts` retain the selected mark basis, adjusted repayment
  date, signed local cash/security components, and common path identity.

Actual ordered assignments, credit configurations and attributions remain
bound to each output. Shared raw marks must reconcile exactly between the
selected views; repo component sums and frozen forward receivables are
checked against reporting-currency financing marks. Separate tests cover
[holding XVA](../tests/unit/api/test_native_mixed_bond_xva.py),
[financing XVA and receipt tampering](../tests/unit/api/test_native_financing_xva.py),
[physical yield role bindings](../tests/unit/api/test_native_financing_roles.py),
and independent [bond](../tests/unit/scenario_pricing/test_lgm_bond_paths.py),
[bond-forward](../tests/unit/scenario_pricing/test_lgm_bond_forward_paths.py)
and [repo path](../tests/unit/scenario_pricing/test_lgm_bond_repo_paths.py)
valuation. These include QuantLib benchmarks, frozen-grid derivative parity,
zero-hazard tests, separate lot/attestation checks and rejected mismatches.

## 5. Scope and limitations

This manually parameterized, exact-event LGM lane supports local indexed-term
swaps, plain deliverable FX forwards, issued/live fixed, zero-coupon and
scoped indexed-term floating cash holdings, and the following financing:

- Pre-maturity fixed or zero-coupon underlying bond forwards; cash or
  same-day physical settlement, clean or dirty and total or per-100 strike,
  both directions and explicit compensation. Delayed cash requires the
  frozen receivable flag.
- Already funded, unexpired fixed or supported term-indexed repo cash legs,
  with fixed or zero-coupon security and explicit independent financing
  principal; no overnight stochastic financing. Adjusted repayment must
  precede underlying final payment.
- Compatible stepped/amortising cash securities reuse the principal
  ledger. Materialized, losslessly represented dated discount curves only;
  all selected roles and query horizons must be covered.

A top-level cash holding must use its model discount curve as reference;
selected financing roles may be distinct explicitly bound local curves.
Floating projections/fixings and FX orientation are explicit.

Excluded: issuer-default or credit-spread risk, nonzero security spreads,
overnight FRNs, ex-coupon entitlement, at-par coupon mode, floating
financing-security coupons, delayed physical settlement, unfunded or
accrued-only repos, callable/convertible/CPI/MBS stochastic pricing,
GMRA/CSA legal closeout, active collateral/MPOR, margin or haircut dynamics,
funding adjustments, stochastic credit, market risk/AAD for this mixed
lane, and native ORE stochastic or file-level parity. Broader deterministic
pricing is separate; see [cash bond pricing](cash-bond-pricing.md) and
[bond financing](bond-financing.md).

The signed mark results are remaining-payment values under the configured
risk-neutral LGM measure, not realised P&L or physical-measure risk forecasts.
