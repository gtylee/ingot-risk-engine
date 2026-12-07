"""Resolve source-index remuneration fixings on the selected ORE LGM paths."""
from __future__ import annotations

from datetime import date
from hashlib import sha256
import json
from pathlib import Path

import QuantLib as ql

from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.collateral.remuneration import PathwiseFixingLedger
from ingot.conventions.indices import make_overnight_index
from ingot.errors import UnsupportedInputError
from .ore_mpor_predecessor import OreMporPredecessorRun


def _pydate(value: ql.Date) -> date:
    return date(value.year(), value.month(), value.dayOfMonth())


def _next_fixing(index: ql.OvernightIndex, update_date: date) -> ql.Date:
    value = ql.Date(update_date.day, update_date.month, update_date.year)
    candidate = index.fixingCalendar().adjust(value, ql.Following)
    for _ in range(15):
        if index.isValidFixingDate(candidate):
            return candidate
        candidate += 1
    raise UnsupportedInputError(
        f"selected overnight index {index.name()} has no nearby fixing date")


def _selected_terms(run: OreMporPredecessorRun, netting_set_id: str | None):
    if netting_set_id is not None:
        return run.request.netting_set(netting_set_id)
    selected = {(term.currency, term.remuneration_index) for term in run.request.netting_sets}
    if len(selected) != 1:
        raise UnsupportedInputError(
            "select one netting set when source remuneration index configurations differ")
    currency, index = next(iter(selected))
    return next(term for term in run.request.netting_sets
                if (term.currency, term.remuneration_index) == (currency, index))


def build_ore_mpor_remuneration_fixing_ledger(
    run: OreMporPredecessorRun, *, netting_set_id: str | None = None,
) -> PathwiseFixingLedger:
    """Project the selected CSA index at each source LGM update date.

    Historical fixings are used when the source provides them, including at
    the scenario reference date. A missing as-of fixing and future overnight
    fixings are projected from the selected index curve conditional on the
    matching currency's LGM state. The returned update series can be consumed
    directly by the collateral kernel, which applies ORE's next-update
    flat-forward rule between model dates.
    """
    if not isinstance(run, OreMporPredecessorRun):
        raise TypeError("source-calibrated ORE MPOR predecessor run is required")
    run.assert_sources_unchanged()
    terms = _selected_terms(run, netting_set_id)
    index_name = terms.remuneration_index.strip().upper()
    try:
        index = make_overnight_index(index_name)
    except ValueError as exc:
        raise UnsupportedInputError(
            f"configured collateral remuneration index is unsupported: {index_name}") from exc
    if index.currency().code().upper() != terms.currency:
        raise UnsupportedInputError("CSA currency differs from its configured overnight index")
    try:
        projection = run.pricing_market.projection_curves[index_name]
    except KeyError as exc:
        raise UnsupportedInputError(
            f"source conditional market lacks the configured remuneration curve {index_name}") from exc
    if projection.currency != terms.currency:
        raise UnsupportedInputError("remuneration projection curve is bound to another currency")
    fixing_file = run.source_files.get("fixingDataFile")
    if fixing_file is None or not Path(fixing_file).is_file():
        raise UnsupportedInputError("source historical fixing file is required for collateral remuneration")
    observed_raw = parse_global_fixings(Path(fixing_file).read_text())
    observed = {(name.strip().upper(), fixing): rate
                for (name, fixing), rate in observed_raw.items()}

    market = run.pricing_market
    dates = market.paths.grid.calendar_dates
    fixing_dates, value_dates, maturity_dates, accruals, rates = [], [], [], [], []
    for update_date in dates:
        fixing = _next_fixing(index, update_date)
        value_date = index.valueDate(fixing)
        maturity_date = index.maturityDate(value_date)
        accrual = float(index.dayCounter().yearFraction(value_date, maturity_date))
        fixing_day, value_day, maturity_day = map(
            _pydate, (fixing, value_date, maturity_date))
        if accrual <= 0 or maturity_date <= value_date:
            raise UnsupportedInputError("configured overnight index returned an invalid accrual period")
        observed_rate = observed.get((index_name, fixing_day))
        if fixing_day < run.source.asof:
            if observed_rate is None:
                raise UnsupportedInputError(
                    f"missing historical source fixing {index_name} on {fixing_day}")
            path_rates = (float(observed_rate),) * len(market.paths.path_ids)
        elif fixing_day == run.source.asof and observed_rate is not None:
            path_rates = (float(observed_rate),) * len(market.paths.path_ids)
        else:
            path_rates = tuple(float(value) for value in market.forward_rate(
                index_name, update_date, value_day, maturity_day, accrual))
        fixing_dates.append(fixing_day)
        value_dates.append(value_day)
        maturity_dates.append(maturity_day)
        accruals.append(accrual)
        rates.append(path_rates)

    source_id = sha256(json.dumps({
        "index": index_name,
        "currency": terms.currency,
        "projection_reference": projection.reference,
        "projection_curve_fingerprint": market.paths.curve_fingerprints.get(projection.reference),
        "model_spec_fingerprint": market.paths.model_spec_fingerprint,
        "source_hashes": run.source_sha256,
    }, sort_keys=True).encode()).hexdigest()
    return PathwiseFixingLedger(
        index_name=index_name,
        currency=terms.currency,
        index_day_counter=index.dayCounter().name(),
        projection_curve_reference=projection.reference,
        update_dates=tuple(dates),
        fixing_dates=tuple(fixing_dates),
        value_dates=tuple(value_dates),
        maturity_dates=tuple(maturity_dates),
        accruals=tuple(accruals),
        rates=tuple(rates),
        path_ids=market.paths.path_ids,
        identity=market.paths.identity,
        source_id=source_id,
    )


__all__ = ["build_ore_mpor_remuneration_fixing_ledger"]
