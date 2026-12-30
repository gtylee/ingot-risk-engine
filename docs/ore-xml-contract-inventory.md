# Which ORE XML configurations actually work?

Run `python3 scripts/ore_xml_contract_inventory.py /path/to/Engine --output inventory.json`.
The generator reads committed public blobs, not the working tree; the default oracle
revision is bf423b2bfe863914618ff8062a28c58038a0d0ab. An offline checkout is sufficient.

**Upstream evidence, not an Ingot support percentage.** 23 shipped schemas expose
7,350 scoped declarations (including types, enumeration entries and structural
references; not 7,350 features). All 398 matching original example entrypoints
were readable. We found 570 distinct (group, parameter name) pairs across 38
groups: 328 have both example and central literal reader evidence, 173 only a
literal read and 69 only example evidence. XSD-only auditing misses open-ended
analytic parameter names; examples alone miss controls explicitly read in C++.
An example-only key is not necessarily unsupported: it may be read dynamically
or outside the two scanned files. Includes record actual edges, not every XSD
present on disk. Negative evidence is never a blanket capability claim.

**Ingot evidence.** See [scoped, machine-readable observations](evidence/ore-xml-contracts.json).
Each has a route, selector and evidence: parse, consumption, numerical comparison
or intentional refusal. Everything else is *unassessed*, not unsupported. The
generator now joins exact analytic/group and parameter keys to route-scoped
evidence IDs. A key may have multiple contrasting selectors: applied on one
value, inert in a controlled mutation, refused on another. A missing
route/key association is unassessed; a reader accepting an XML token is not
a pricing claim. Nested CSA and simulation-schema selectors remain in the
catalogue even when absent from the top-level parameter census.
The catalogue records its Ingot baseline, pinned upstream Git blob identities
and distinct ordinary, saved replay, and typed-policy routes. The generator
verifies those identities and attaches no catalogue evidence to a different
ORE revision. Existing [original example
coverage](ore-example-coverage.md) measures a different thing.

**First repair.** The public definitions reader no longer rejects the obsolete
Scenario element; the cross-asset model reader no longer requires it. Both now
validate Sobol ordering/direction tokens with the pinned native reader's exact
case-sensitive vocabulary and default only on omission. Non-default valid options
are preserved; the existing Steps/JoeKuoD7 stream still rejects other choices
rather than silently simulating the wrong paths. Other specialised CLI guards
still require explicit Simple. No pricing, CVA, or performance claim follows.

**Next engineering tranche, in order:**

1. Resolve effective Setup and Markets values on each active request route.
   First acceptance matrix: Setup/baseCurrency only, npv/baseCurrency only,
   both equal, both conflicting, and neither. Pinned oreapp.cpp:694 gives
   Setup priority before falling back to npv. Compare effective currency,
   report headers *and* a nontrivial converted cashflow against native ORE.
   Then cover named pricing vs simulation market configurations and overrides.
2. Resolve referenced curve configurations, conventions, quotes and pricing
   engine/model parameters as a graph; mutate one live dependency at a time.
   Require a changed numerically correct result or an explicit, specific refusal.
   Keep an unrelated-parameter control, and test missing reference IDs.
3. Propagate simulation settings through each actual CLI/exposure route, not
   only readers. Start with omitted Scenario and supported stream defaults.
   For non-default Sobol modes require native path vectors before enabling.
4. Expand products, sensitivity, stress and XVA by analytic type and report.
   Keep registered extensions, indirect getters, dynamic parameter names, and
   programmatic-only or downstream configuration outside the literal census
   until an identified reader and fixture establish their semantics.
