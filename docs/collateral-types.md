# Collateral value objects

`ingot.collateral.types` remains the compatibility import path for every
collateral value object and its previously imported private validators. The
definitions live in four cohesive modules: `_validation.py` for shared checks,
`margin_types.py` for CSA terms, margin event schedules and state paths,
`closeout_types.py` for closeout schedules and raw results, and `gap_types.py`
for paid cashflow ledgers, accumulation factors and gap paths.

This split changes module placement only. Constructor fields, validation,
currency and scenario identity rules, array axes, and margin/MPOR behavior are
unchanged.
