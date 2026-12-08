# Report and source-adapter inventory

> **Checkpoint evidence.** This note preserves the recorded scope, results and limitations of its stated implementation revision; later work may have superseded individual blockers. See [current status](current-status.md) for today’s supported scopes.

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
| Original Exposure curves source assembly | `adapters/report_inputs/original_curves.py` |
| CurveBuilding source selection and candidate builders | `adapters/report_inputs/curvebuilding.py`, `curvebuilding_candidates.py`, `curvebuilding_contracts.py`, `curvebuilding_source_contracts.py` |
| MinimalSetup deterministic report inputs | `adapters/report_inputs/minimal_setup_reports.py` |
| MinimalSetup yield and volatility calibration assembly | `adapters/report_inputs/minimal_setup_calibration.py`, `minimal_setup_calibration_manifest.py`, `minimal_setup_calibration_market.py`, `minimal_setup_volatility.py` |
| MinimalSetup simulation artifact input assembly | `adapters/report_inputs/minimal_setup_simulation.py` |
| Generic rawcube and aggregation-data serialization | `reports/minimal_setup_simulation.py` |
| Selected built-market curve report values | `adapters/report_inputs/ore_curves.py` |
| Generic curve CSV data and rendering | `reports/curves.py`, `reports/minimal_setup.py` |
| ORE curve analytic, market selection, and grid definitions | `ore_definitions/curves.py` |
| Generic calibration CSV schemas and rendering | `reports/market_calibration.py`, `market_calibration_vols.py`, `market_calibration_full.py` |
| Reusable additional-result schemas and formatting | `reports/additional_result_values.py`, `additional_result_events.py`, `additional_result_schema.py`, `additional_result_serialization.py` |
| Source-specific generic FX-forward result population | `adapters/report_inputs/fx_forward_additional_results.py` |

Each new Python source file is below 20,000 bytes; the largest is the
European swaption source parser at 17,624 bytes. No pricing convention or
report value was changed. Focused report tests passed, and the CCS, cap/floor,
and European swaption CSVs compared byte-for-byte with output generated from
the pre-refactor `41efdba` checkout.

## Remaining migration debt

Reusable renderers remaining in `reports/` consume typed row or value data and
do not open source files. The protected
`adapters/report_inputs/exposure_european_swaption_valuation.py` still imports
the ORE CSV column constants and maturity-time helper from `reports.ore_csv`;
that import boundary needs migration in the product lane before the schema
helpers can be removed from the module.
