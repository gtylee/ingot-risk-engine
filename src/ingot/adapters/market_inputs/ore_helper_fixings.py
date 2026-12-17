"""Request-scoped QuantLib fixing history for source calibration helpers."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import QuantLib as ql

from ingot.adapters.ore_fixing_selection import applicable_fixings_for_index
from ingot.domain.fixings import FixingSelection
from ingot.market_builders.future_helper import _exact_history
from ingot.conventions.indices import make_index, resolve_index


def fixing_policy_request(selection: FixingSelection | None, *, curve_config_file,
                          conventions_file, fixing_data_file=None, **extra):
    if selection is not None and not selection.source_is_unchanged():
        raise ValueError("fixing source changed after request binding")
    return SimpleNamespace(
        curve_config_file=curve_config_file, conventions_file=conventions_file,
        fixing_data_file=(fixing_data_file if fixing_data_file is not None else
                          selection.source_path if selection is not None else None),
        context=SimpleNamespace(asof=selection.asof) if selection is not None else None,
        imply_todays_fixings=(selection.imply_todays_fixings if selection is not None else None),
        fixing_cutoff=(selection.cutoff if selection is not None else None),
        fixing_selection=selection, **extra)


def selected_index_fixings(selection: FixingSelection | None, index_name: str):
    if selection is None:
        return {}
    return {ql.Date.from_date(day): value
            for day, value in applicable_fixings_for_index(selection, index_name).items()}


@contextmanager
def index_history(index, fixing_values):
    with _exact_history(index, fixing_values):
        yield


@contextmanager
def selected_index_history(index, selection: FixingSelection | None, index_name: str):
    if selection is None:
        yield
        return
    with index_history(index, selected_index_fixings(selection, index_name)):
        yield


@contextmanager
def selected_curve_history(spec, selection: FixingSelection | None):
    """Install only selected histories for indexes used by one helper recipe."""
    if selection is None:
        yield
        return
    names = set()
    quote_specs = {row.quote_id: row for row in spec.quote_specs}

    def add_name(name, tenor=None):
        if not name:
            return
        try:
            convention = resolve_index(name, tenor=tenor,
                                       override=spec.index_overrides.get(name))
        except ValueError:
            return
        names.add((convention.name, convention.tenor))

    for segment in spec.helper_segments:
        terms = segment.deposit
        if terms is not None and terms.index_based:
            for quote_id in segment.quote_ids:
                add_name(terms.index_name, quote_specs[quote_id].tenor)
        for terms in (segment.ois, segment.fra, segment.swap,
                      segment.future, segment.average_ois):
            if terms is not None and getattr(terms, "index_name", None):
                tenor = quote_specs[segment.quote_ids[0]].index_tenor
                add_name(terms.index_name, tenor)
        if segment.tenor_basis is not None:
            for quote_id in segment.quote_ids:
                parts = quote_id.split("/")
                if len(parts) == 7:
                    add_name(segment.tenor_basis.pay_index, parts[3])
                    add_name(segment.tenor_basis.receive_index, parts[5])
    with ExitStack() as stack:
        for name, tenor in sorted(names):
            override = spec.index_overrides.get(name)
            index = make_index(name, tenor=tenor, override=override)
            stack.enter_context(selected_index_history(index, selection, name))
        yield
