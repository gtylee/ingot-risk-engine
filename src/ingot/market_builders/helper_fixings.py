"""Request-scoped fixing history for QuantLib calibration helpers."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager

import QuantLib as ql

from ingot.conventions.indices import make_index, resolve_index
from ingot.domain.fixings import FixingSelection
from ingot.errors import UnsupportedInputError
from ingot.market_builders.future_helper import _exact_history


def selected_index_fixings(selection: FixingSelection | None, index_name: str):
    if selection is None:
        return {}
    if not selection.source_is_unchanged():
        raise UnsupportedInputError("fixing source changed after request binding")
    result = {}
    for (raw_name, fixing_date), value in selection.fixings.items():
        if raw_name.upper() != index_name.upper():
            continue
        if fixing_date in result and result[fixing_date] != value:
            raise UnsupportedInputError(
                f"conflicting fixing aliases for {index_name} on {fixing_date}")
        result.setdefault(fixing_date, value)
    return {ql.Date.from_date(day): value for day, value in result.items()}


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
    """Install only selected source-observed fixings for a helper recipe."""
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
