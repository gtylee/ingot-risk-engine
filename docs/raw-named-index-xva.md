# Bounded raw EUR named-index XVA

`price_raw_named_index_xva` accepts one EUR fixed/EURIBOR-6M swap from
`ore.xml`. It compiles unpaid contractual cashflows, uses raw historical
fixings, bootstraps a separately quoted projection curve, and calibrates the
EUR LGM model to a raw swaption quote on the ACT/365F model view of the
configured discount curve. The event grid is the union of observation,
fixing, accrual, payment, default, margin observation, and closeout dates.

The two named SpreadCDS curves use their own credit day counter and the same
dated discount source used to construct the model view. The adapter checks
currency, obligor, configured discount curve ID, source digest, and CDS quote
repricing. FVA uses the selected pricing discount curve as its OIS base, as
in ORE's XVA calculator. Borrowing and lending curves come from separate raw
zero quotes. The raw OIS quote is validated but does not override the selected
discount curve; the returned OIS funding digest identifies that selected
source. Funding consumes signed raw marks and normalized LGM
numeraires; closeout divides by the numeraire once. The returned metrics are
only NPV, CVA, DVA, FCA, FBA, and FVA. The credit adjustment does not include
funding, and no unsupported full XVA report columns are emitted.

The files under `tests/fixtures/scenario_eur_swap/Input` contain deliberately
constructed market quotes. The tests verify the mechanics and economic
identities, not a native ORE pathwise output comparison. The historical
single-curve synthetic-credit route remains available separately.
