"""Nominal-only replay of the pinned ORE calibration collector's lookup order."""
from __future__ import annotations

from ingot.adapters.ore_market_selection import resolve_pricing_configuration


def _report_pass(roots, graph, sections, already_reported):
    """Replay each analytic's lazy market independently; deduplicate output across passes."""
    reached = set()
    reached_by = {}
    visiting = set()

    def reach(ref, cause):
        if ref in reached:
            return
        if ref in visiting or ref not in graph:
            raise ValueError(f"incomplete nominal calibration dependency evidence: {ref}")
        visiting.add(ref)
        for dependency in graph[ref]:
            reach(dependency, ("bootstrap", ref))
        visiting.remove(ref)
        reached.add(ref)
        reached_by[ref] = cause

    for ref in roots:
        reach(ref, ("consumer", ref))

    def trigger_chain(ref):
        cause = reached_by[ref]
        if cause[0] == "bootstrap":
            return (cause, *trigger_chain(cause[1]))
        return (cause,)

    rows = []
    for section in ("DiscountingCurves", "YieldCurves", "IndexForwardingCurves"):
        for key, ref in sorted(sections[section].items()):
            # Native MarketCalibrationReport finds the curve calibration
            # entry BEFORE resolving the index. The index lookup can make a
            # dependency (or an alias of the index itself) reportable later.
            present = ref in reached
            if section == "IndexForwardingCurves":
                reach(ref, ("report_index_lookup", key))
            if present and ref not in already_reported:
                already_reported.add(ref)
                rows.append(dict(section=section, key=key, reference=ref,
                                 trigger_chain=trigger_chain(ref)))
    return tuple(rows)


def nominal_report_lookup_evidence(assembly, pricing, xva):
    """Explain nominal selection from completed paths and successful build edges.

    This replay neither builds additional market objects nor proves coverage of
    other market families. Keep the canonical companions withheld independently.
    """
    try:
        assembly.assert_sources_unchanged()
        market = resolve_pricing_configuration(assembly.source_files["marketConfigFile"], "default")
        defaults = {key: mapping.values for key, mapping in market.objects.items()}
        graph = assembly.selected_curve_dependencies
        reported = set()
        rows = {}
        for consumer, roots in (("PRICING", pricing), ("XVA", xva)):
            rows[consumer] = _report_pass(roots.metadata()["physical_references"],
                                          graph, defaults, reported)
    except (KeyError, ValueError):
        return None
    return dict(scope="nominal lookup-order replay; not complete calibration",
                curve_config_sha256=assembly.source_sha256["curveConfigFile"],
                first_reported=rows)
