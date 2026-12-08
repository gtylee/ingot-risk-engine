# Supplied-path endpoint CVA/DVA for original Exposure products

INGOT now has a common, provenance-checked endpoint XVA bridge for existing
source-bound FX, cap/floor and FRA path marks. The bridge reads original ORE
portfolio netting assignments, nets trades before taking positive/negative
exposure, deflates once by the matching domestic account, and calls the
existing CVA/DVA kernel with explicit credit inputs.

The adapter is not an ORE XVA replacement. Scenario paths and model
parameters are still supplied by the caller; the current product path adapters
are bounded diagnostics. Credit curves must also be supplied explicitly.
This endpoint calculation excludes active CSA collateral, MPOR, stochastic
default and the moving conditional market construction being developed for
CCS. It must not be described as full original-Exposure parity.

## API

For the source-bound FX and cap/floor path API:

    from ingot.adapters.scenario_inputs.exposure_endpoint_xva import (
        build_endpoint_xva_report,
        read_ore_netting_assignments,
        render_endpoint_xva_csv,
    )
    from ingot.exposure import CreditInputs

    portfolio = market.assembly.source_files["portfolioFile"]
    assignments = read_ore_netting_assignments(
        portfolio,
        values.trade_ids,
        expected_sha256=market.assembly.source_sha256["portfolioFile"],
    )
    credit = CreditInputs(
        dates=(asof, *default_dates),
        counterparty_survival=(1.0, *counterparty_survival),
        own_survival=(1.0, *own_survival),
        counterparty_recovery=counterparty_recovery,
        own_recovery=own_recovery,
        clock_id=paths.grid.model_clock,
        provenance="caller-supplied:<source identifier>",
    )
    report = build_endpoint_xva_report(
        values, paths, assignments, credit, netting_set=netting_set
    )
    csv_text = render_endpoint_xva_csv(report)

The survival schedules include the reference date at probability one, followed
by the same dates as the exposure/default events. Each subsequent interval's
CVA/DVA contribution uses netted positive/negative path exposure after one
numeraire deflation. The CSV includes raw EPE/ENE/PFE on the source path grid
and deflated exposure plus credit adjustments only at the explicit credit
dates.

For FRA path marks, pass the matching
ExposureFraPricingDiagnostic as fra_source; it binds the cashflows and
resampled simulation curves to the exact source mark result. For FX and
cap/floor, the path-value object verifies model, curve, grid and path-array
fingerprints against the supplied domestic paths. The netting parser also
requires the portfolio file's SHA-256 from the selected source assembly.

## Verification and limits

The scenario-pricing tests run all three source product families through this
bridge using explicit synthetic credit inputs. They verify source portfolio
hashes, netting-set assignment, path identity, dated report totals and
rejection of altered portfolio content or assignment order. They demonstrate
kernel integration, not independent native XVA reconciliation. The CSV is a
new diagnostic output and does not claim the original ORE XVA or exposure
report schema.
