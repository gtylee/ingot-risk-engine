# Configured currency markets in MinimalSetup

`build_minimal_setup_configured_market()` resolves a two-currency model from
`simulation.xml`, then builds the discount, forwarding, and FX spot roles from
the selected ORE market configuration. Currency order, index names, curve IDs,
FX orientation, and the market selector come from those source files. The
market is bound to the parsed source bytes and can be revalidated before use.

The current source market recipe supports one direct zero quote per selected
curve and indexes supported by the installed QuantLib bindings. Each model
currency needs a selected discount curve and at least one separate forwarding
curve. FX spot references must follow the model's configured foreign/domestic
pair. Unsupported curve segments, conventions, missing mappings, or stale
source files fail closed.

This closure generalizes market and fixed-parameter model-input resolution; it
does not claim that the complete MinimalSetup calibration, product, simulation,
or XVA pipeline supports every currency pair. Those paths retain their own
explicit capability checks. In particular, the original EUR/GBP joint
calibration and report path remains the accepted source case.

The two non-EUR checks use constructed, source-bound USD/CHF and CHF/USD input
sets to exercise role selection and independent quote repricing. They establish
the adapter's supported market mechanics, not native ORE parity for those new
currency pairs.
