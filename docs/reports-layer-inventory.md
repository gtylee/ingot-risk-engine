# Report and source-adapter inventory

The report package now owns reusable value schemas, CSV formatting, and
analytics over computed inputs. Pinned ORE XML and portfolio interpretation
lives under `ingot.adapters.report_inputs`. The old `reports.*` implementation
modules were removed; internal callers and tests import the new owners
directly, with no compatibility facade.

## Moved in this pass

| Responsibility | New modules |
| --- | --- |
| MinimalSetup XVA request and source closure | `adapters/report_inputs/minimal_setup_xva_source.py`, `minimal_setup_xva_processing.py`, `minimal_setup_xva_joint.py` |
| European swaption source parser and report | `exposure_european_swaption_types.py`, `exposure_european_swaption_source.py`, `exposure_european_swaption_schedule.py`, `exposure_european_swaption_cashflows.py`, `exposure_european_swaption_valuation.py`, `exposure_european_swaption_results.py`, `exposure_european_swaption_report.py` |
| CCS source report inputs | `exposure_ccs_types.py`, `exposure_ccs_results.py`, `exposure_ccs_ledger.py`, `exposure_ccs_report.py` |
| Exposure FX forwards and options | `exposure_fx_types.py`, `exposure_fx_source.py`, `exposure_fx_market.py`, `exposure_fx_forward.py`, `exposure_fx_option.py` |
| Original cap/floor additional results | `exposure_capfloor_additional_results.py` |
| Original FRA deterministic reports | `exposure_fra_types.py`, `exposure_fra_source.py`, `exposure_fra_reports.py` |
| Reusable additional-result schemas and formatting | `reports/additional_result_values.py`, `additional_result_events.py`, `additional_result_schema.py`, `additional_result_serialization.py` |
| Source-specific generic FX-forward result population | `adapters/report_inputs/fx_forward_additional_results.py` |

Each new Python source file is below 20,000 bytes; the largest is the
European swaption source parser at 17,567 bytes. No pricing convention or
report value was changed. Focused report tests passed, and the CCS, cap/floor,
and European swaption CSVs compared byte-for-byte with output generated from
the pre-refactor `41efdba` checkout.

## Remaining source-bound report modules

These files still interpret pinned source inputs or build example-specific
report bundles and are candidates for a later move into
`adapters/report_inputs/`:

* `reports/minimal_setup.py`, `minimal_setup_calibration.py`, and
  `minimal_setup_simulation.py` handle the pinned MinimalSetup reports.
* `reports/market_calibration_full.py` and `market_calibration_vols.py`
  assemble source-bound calibration report rows.
* `reports/original_curves.py` and `ore_curves_request.py` inspect selected
  original ORE curve report requests.

The `reports/curvebuilding*.py` modules were not changed because the separate
CurveBuilding workstream owns their removal candidates.

Reusable report contracts remaining in `reports/` include `schema.py`,
`ore_csv.py`, the additional-result schemas and serializer, `curves.py`,
`exposure.py`, and `xva.py`. `market_calibration.py` and `historical_swap.py`
consume computed metadata or values rather than opening the pinned example
entrypoints.
