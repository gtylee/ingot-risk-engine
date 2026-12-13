"""Classic sensitivity valuation helpers for counterparty credit shocks."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

from ingot.adapters.report_inputs.exposure_ccs_xva_source import build_selected_ccs_credit
from ingot.adapters.report_inputs.exposure_linear_xva_source_binding import _source_binding
from ingot.adapters.report_inputs.exposure_linear_xva_controls import FUNDING_FIELDS
from ingot.errors import UnsupportedInputError
from ingot.exposure import compute_cva_dva
from ingot.market_risk.xva_sensitivity import XvaEntity, XvaScenarioValuation


def require_classic_sensitivity_scope(run, shifts) -> None:
    """Keep classic scenario stacks inside the native-proven pure-credit scope."""
    params, _bindings, _expired, counterparties, _path, _digest, _active_terms = _source_binding(
        run.source, allow_sensitivity_base=True)
    counterparty_names = frozenset(counterparties.values())
    own_name = params.get("dvaName", "")
    own_aliases = set()
    if own_name:
        assembly = run.source.assembly
        for role_name in ("pricing", "simulation"):
            mappings = assembly.roles[role_name].selector.objects.get("DefaultCurves")
            references = mappings.values if mappings is not None else {}
            own_reference = references.get(own_name)
            if not own_reference:
                raise UnsupportedInputError(
                    f"selected {role_name} role has no default-curve mapping for own obligor {own_name}")
            own_aliases.update(
                counterparty for counterparty in counterparty_names
                if references.get(counterparty) == own_reference)
    own_overlap_names = ({own_name} & counterparty_names) | own_aliases
    unsupported = tuple(shift for shift in shifts if (
        shift.key.kind != "SURVIVAL_PROBABILITY"
        or shift.label.name not in counterparty_names))
    own_overlap_shifts = tuple(shift for shift in shifts
                               if shift.key.kind == "SURVIVAL_PROBABILITY"
                               and shift.label.name in own_overlap_names)
    if own_overlap_shifts:
        names = ", ".join(dict.fromkeys(shift.label.name for shift in own_overlap_shifts))
        raise UnsupportedInputError(
            "own-credit risk factors overlap the verified counterparty sensitivity scope: "
            f"{own_name} ({names})")
    shared_reference_shifts = []
    assembly = run.source.assembly
    for role_name in ("pricing", "simulation"):
        role = assembly.roles.get(role_name)
        mappings = (role.selector.objects.get("DefaultCurves") if role is not None else None)
        if mappings is None:
            continue
        names_by_reference = {}
        for counterparty in counterparty_names:
            reference = mappings.values.get(counterparty)
            if reference:
                names_by_reference.setdefault(reference, set()).add(counterparty)
        for shift in shifts:
            if shift.key.kind != "SURVIVAL_PROBABILITY":
                continue
            name = shift.label.name
            reference = mappings.values.get(name)
            aliases = names_by_reference.get(reference, set()) - {name} if reference else set()
            if name in counterparty_names and aliases:
                shared_reference_shifts.append((role_name, name, tuple(sorted(aliases))))
    if shared_reference_shifts:
        details = "; ".join(
            f"{role} {name} shares its resolved default-curve reference with {', '.join(aliases)}"
            for role, name, aliases in shared_reference_shifts)
        raise UnsupportedInputError(
            "classic XVA sensitivity cannot shift counterparties that share a resolved "
            f"physical credit reference: {details}")
    if unsupported:
        own = tuple(shift.label.name for shift in unsupported
                    if own_name and shift.label.name == own_name)
        if own:
            reason = "own-credit risk factors are outside the verified classic sensitivity scope: " + ", ".join(own)
        else:
            labels = ", ".join(shift.label.ore_type + "/" + shift.label.name
                                for shift in unsupported)
            reason = "classic XVA sensitivity stacks are supported only for counterparty " \
                f"survival-probability shifts; unsupported risk factors: {labels}"
        raise UnsupportedInputError(
            reason)


def base_valuation(run, draws_id: str) -> XvaScenarioValuation:
    values = {}
    for net, result in run.adjustments_by_netting_set.items():
        values[XvaEntity(net)] = {
            "CVA": result.cva, "DVA": result.dva,
            **run.funding_by_netting_set[net],
        }
    for trade, result in run.adjustments_by_trade.items():
        net = run.assignments.netting_sets[run.assignments.trade_ids.index(trade)]
        values[XvaEntity(net, trade)] = {
            "CVA": result.cva, "DVA": result.dva,
            **run.funding_by_trade[trade],
        }
    paths = run.raw_cube.path_ids
    valuation_id = sha256(repr((run.source.assembly.entrypoint, run.raw_cube.identity,
                                tuple((str(k), tuple(sorted(v.items())))
                                      for k, v in values.items()))).encode()).hexdigest()
    return XvaScenarioValuation(valuation_id, draws_id, paths, run.raw_cube.currency, values)


def counterparty_survival_valuation(run, survival_overrides, draws_id: str):
    """Reintegrate static CVA/DVA over immutable profiles for CP-only shocks."""
    if run.active_exposure_by_netting_set:
        return None
    assembly = run.source.assembly
    params, _bindings, _expired, counterparties, _path, _digest, active_terms = _source_binding(
        run.source, allow_sensitivity_base=True)
    if active_terms or params.get("dynamicCredit", "N") != "N":
        return None
    # Funding uses the changed survival probabilities in its own integration.
    # Let the full source rebuild recalculate it rather than reusing base funding.
    if set(FUNDING_FIELDS) <= set(run.computed_adjustments):
        return None
    own = params.get("dvaName", "")
    obligors = tuple(sorted({*counterparties.values(), *([own] if own else [])}))
    _base, _recovery, references, _credit_digest = build_selected_ccs_credit(
        assembly, obligors, run.raw_cube.dates, market_role="simulation")
    values = {}
    for net, profile in run.profiles_by_netting_set.items():
        old_credit = run.credit_by_netting_set[net]
        reference = references[counterparties[net]]
        survival = survival_overrides.get(reference, old_credit.counterparty_survival)
        result = compute_cva_dva(profile, replace(old_credit, counterparty_survival=survival))
        values[XvaEntity(net)] = {
            "CVA": result.cva, "DVA": result.dva,
            **run.funding_by_netting_set[net],
        }
    for trade, profile in run.profiles_by_trade.items():
        net = run.assignments.netting_sets[run.assignments.trade_ids.index(trade)]
        result = compute_cva_dva(profile, replace(
            run.credit_by_netting_set[net],
            counterparty_survival=survival_overrides.get(
                references[counterparties[net]],
                run.credit_by_netting_set[net].counterparty_survival)))
        values[XvaEntity(net, trade)] = {
            "CVA": result.cva, "DVA": result.dva,
            **run.funding_by_trade[trade],
        }
    valuation_id = sha256(repr((run.raw_cube.identity, tuple(sorted(survival_overrides.items())),
                                tuple((str(key), tuple(sorted(row.items())))
                                      for key, row in values.items()))).encode()).hexdigest()
    return XvaScenarioValuation(valuation_id, draws_id, run.raw_cube.path_ids,
                                run.raw_cube.currency, values)


__all__ = ["base_valuation", "counterparty_survival_valuation"]
