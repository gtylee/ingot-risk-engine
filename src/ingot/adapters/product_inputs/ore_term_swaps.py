"""Compile ordinary fixed/Ibor same-currency swaps from raw ORE source."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Mapping
from xml.etree import ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_trade_input import _parse_leg
from ingot.adapters.ore_netting_identity import ore_netting_id
from ingot.adapters.ore_swap_portfolio import parse_global_fixings
from ingot.adapters.ore_exercise_conventions import validate_standard_index_declarations
from ingot.conventions.indices import make_index, resolve_index, resolve_index_dates
from ingot.conventions.daycounts import day_counter as resolve_day_counter
from ingot.domain.cashflows import CashflowSpec
from ingot.domain.trades import Swap
from ingot.errors import UnsupportedInputError
from ingot.market.ql_conventions import _bday, _calendar, _date, _period, _pydate


@dataclass(frozen=True, slots=True)
class OreTermSwapPortfolio:
    trades: tuple[Swap, ...]
    cashflows: tuple[CashflowSpec, ...]
    ibor_indices: Mapping[str, ql.IborIndex]
    fixing_days_by_leg: Mapping[tuple[str, int], int]
    observed_fixings: Mapping[tuple[str, date], float]
    source_sha256: tuple[tuple[str, str], ...]
    conventions_sha256: str

    def __post_init__(self) -> None:
        trades, cashflows = tuple(self.trades), tuple(self.cashflows)
        if (not trades or any(not isinstance(trade, Swap) for trade in trades)
                or tuple(trade.trade_id for trade in trades)
                != tuple(dict.fromkeys(trade.trade_id for trade in trades))
                or {flow.trade_id for flow in cashflows}
                != {trade.trade_id for trade in trades}):
            raise ValueError("term swap portfolio requires unique source swap contracts and coupons")
        object.__setattr__(self, "trades", trades)
        object.__setattr__(self, "cashflows", cashflows)
        for name in ("ibor_indices", "fixing_days_by_leg", "observed_fixings"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        hashes = tuple(self.source_sha256)
        if (len({key for key, _ in hashes}) != len(hashes)
                or len(self.conventions_sha256) != 64
                or any(ch not in "0123456789abcdef" for ch in self.conventions_sha256)):
            raise ValueError("source swap input hashes must be uniquely named")
        object.__setattr__(self, "source_sha256", hashes)


def _text(node: ET.Element, path: str, label: str) -> str:
    values = node.findall(path)
    if len(values) != 1 or not (values[0].text or "").strip():
        raise UnsupportedInputError(f"source swap requires exactly one {label}")
    return (values[0].text or "").strip()


def _source_leg(node: ET.Element, trade_id: str) -> tuple[object, date | None, date | None]:
    schedule = node.find("./ScheduleData/Rules")
    if schedule is None:
        raise UnsupportedInputError("source swap schedule rules are missing")
    first_raw = (schedule.findtext("./FirstDate") or "").strip()
    last_raw = (schedule.findtext("./LastDate") or "").strip()
    first = date.fromisoformat(first_raw) if first_raw else None
    last = date.fromisoformat(last_raw) if last_raw else None
    # The domain trade parser rejects explicit stub dates; this adapter retains
    # them in the compiled QuantLib schedule and delegates every other term check.
    clone = ET.fromstring(ET.tostring(node, encoding="utf-8"))
    clone_schedule = clone.find("./ScheduleData/Rules")
    for tag in ("FirstDate", "LastDate"):
        target = clone_schedule.find(tag)
        if target is not None:
            clone_schedule.remove(target)
    try:
        leg = _parse_leg(clone)
    except (ValueError, UnsupportedInputError) as exc:
        raise UnsupportedInputError(f"unsupported source leg in {trade_id}: {exc}") from exc
    return leg, first, last


def compile_ore_term_swap_portfolio(
    portfolio_file: Path, fixing_file: Path, asof: date, *,
    conventions_file: Path,
    trade_ids: tuple[str, ...] | None = None,
    ignore_source_break_actions: bool = False,
) -> OreTermSwapPortfolio:
    """Resolve a same-currency fixed/Ibor subset and retain full source digests.

    Source Break actions are permitted only for the explicitly validated
    do-not-exercise policy used by the predecessor route.
    """
    raw = portfolio_file.read_bytes()
    fixing_raw = fixing_file.read_bytes()
    conventions_raw = conventions_file.read_bytes()
    validate_standard_index_declarations(ET.fromstring(conventions_raw), lane="ordinary term swap lane")
    root = ET.fromstring(raw)
    if root.tag != "Portfolio" or any(node.tag != "Trade" for node in root):
        raise UnsupportedInputError("term swap portfolio root must be Portfolio")
    trades, cashflows, fixing_days, indices = [], [], {}, {}
    source_ids = tuple(node.get("id", "") for node in root.findall("./Trade"))
    if (not all(source_ids) or len(set(source_ids)) != len(source_ids)
            or (trade_ids is not None and (not trade_ids or len(set(trade_ids)) != len(trade_ids)
                or not set(trade_ids) <= set(source_ids)))):
        raise UnsupportedInputError("selected ordinary swap identities differ from source portfolio")
    seen = []
    for node in root.findall("./Trade"):
        if trade_ids is not None and node.get("id") not in trade_ids:
            continue
        trade_id = (node.get("id") or "").strip()
        if not trade_id or trade_id in seen or _text(node, "./TradeType", "TradeType") != "Swap":
            raise UnsupportedInputError("term swap portfolio must contain unique named Swaps")
        seen.append(trade_id)
        required = {"TradeType", "Envelope", "SwapData"}
        actions = node.find("TradeActions")
        if actions is not None:
            # Existing MPOR source explicitly sets exerciseNextBreak=N.
            # Other source routes cannot silently ignore lifecycle economics.
            if (not ignore_source_break_actions or not len(actions)
                    or any(action.tag != "TradeAction" or action.findtext("Type") != "Break"
                           for action in actions)):
                raise UnsupportedInputError(f"unsupported trade action in {trade_id}")
            required.add("TradeActions")
        if (set(node.attrib) != {"id"} or {child.tag for child in node} != required
                or len(node) != len(required)):
            raise UnsupportedInputError(f"unsupported or duplicate source term swap fields in {trade_id}")
        swap_data = node.find("./SwapData")
        if (swap_data is None or any(child.tag != "LegData" for child in swap_data)):
            raise UnsupportedInputError(f"unsupported source SwapData in {trade_id}")
        envelope = node.find("./Envelope")
        if (envelope is None or any(child.tag not in {"CounterParty", "NettingSetId", "NettingSetDetails", "AdditionalFields"}
                                    for child in envelope)
                or len(envelope.findall("AdditionalFields")) > 1
                or any(len(child) or (child.text or "").strip() for child in envelope.findall("AdditionalFields"))):
            raise UnsupportedInputError(f"source swap {trade_id} has no Envelope")
        counterparty = _text(envelope, "./CounterParty", "CounterParty")
        netting = ore_netting_id(envelope)
        leg_nodes = node.findall("./SwapData/LegData")
        if len(leg_nodes) != 2:
            raise UnsupportedInputError(f"source swap {trade_id} must have exactly two legs")
        trade_legs = []
        for leg_no, leg_node in enumerate(leg_nodes):
            leg, first_date, last_date = _source_leg(leg_node, trade_id)
            trade_legs.append(leg)
            calendar = _calendar(leg.calendar)
            eom_text = (leg_node.findtext("./ScheduleData/Rules/EndOfMonth") or "").strip().lower()
            if eom_text not in {"", "false", "n", "0", "true", "y", "1"}:
                raise UnsupportedInputError(f"unknown source EndOfMonth flag in {trade_id}")
            end_of_month = eom_text in {"true", "y", "1"}
            ql_schedule = ql.Schedule(
                _date(leg.start), _date(leg.end), _period(leg.tenor), calendar,
                _bday(leg.convention), _bday(leg.term_convention),
                ql.DateGeneration.Forward, end_of_month,
                _date(first_date) if first_date else ql.Date(),
                _date(last_date) if last_date else ql.Date(),
            )
            dates = tuple(_pydate(value) for value in ql_schedule)
            if first_date is not None and first_date not in dates:
                raise UnsupportedInputError(f"source first stub date is absent from compiled schedule: {trade_id}")
            if last_date is not None and last_date not in dates:
                raise UnsupportedInputError(f"source last stub date is absent from compiled schedule: {trade_id}")
            try:
                coupon_dc = resolve_day_counter(leg.day_count)
            except ValueError as exc:
                raise UnsupportedInputError(
                    f"unsupported source coupon day count {leg.day_count!r}") from exc
            selected_index = None
            resolved_fixing_days = None
            if leg.leg_type == "float":
                convention = resolve_index(leg.index, tenor=leg.tenor)
                if convention.overnight:
                    raise UnsupportedInputError("overnight coupons are outside the term swap compiler")
                selected_index = make_index(leg.index, tenor=leg.tenor)
                if selected_index.currency().code() != leg.currency:
                    raise UnsupportedInputError("term swap index currency differs from leg currency")
                resolved_fixing_days = (leg.fixing_days if leg.fixing_days_explicit
                                        else selected_index.fixingDays())
                fixing_days[(trade_id, leg_no)] = resolved_fixing_days
                indices[leg.index] = selected_index
            for cashflow_no, (start, end) in enumerate(zip(dates, dates[1:]), start=1):
                payment = _pydate(calendar.adjust(_date(end), _bday(leg.payment_convention or leg.convention)))
                accrual = float(coupon_dc.yearFraction(_date(start), _date(end)))
                fixing_date = value_date = maturity_date = index_accrual = index_day_count = None
                if selected_index is not None:
                    # FloatingRateCoupon uses Preceding even for a zero
                    # coupon lag on a different contractual schedule calendar.
                    fixing_qld = selected_index.fixingCalendar().advance(
                        _date(start), -resolved_fixing_days, ql.Days, ql.Preceding)
                    fixing_date = _pydate(fixing_qld)
                    named = resolve_index_dates(leg.index, fixing_date)
                    value_date, maturity_date = named.value_date, named.maturity_date
                    index_accrual, index_day_count = named.index_accrual, named.convention.day_count
                cashflows.append(CashflowSpec(
                    trade_id, leg_no, cashflow_no, payment, start, end, accrual,
                    leg.notional, leg.payer, leg.currency,
                    fixed_rate=leg.fixed_rate if leg.leg_type == "fixed" else None,
                    index=leg.index if leg.leg_type == "float" else None,
                    spread=leg.spread, fixing_date=fixing_date,
                    index_maturity_date=maturity_date, index_value_date=value_date,
                    index_accrual=index_accrual, index_day_count=index_day_count,
                    coupon_day_count=leg.day_count,
                ))
        if (len({leg.currency for leg in trade_legs}) != 1
                or {leg.leg_type for leg in trade_legs} != {"fixed", "float"}
                or len({leg.payer for leg in trade_legs}) != 2
                or len({(leg.start, leg.end, leg.notional) for leg in trade_legs}) != 1):
            raise UnsupportedInputError(f"source swap {trade_id} is not a same-currency fixed/float swap")
        trades.append(Swap(trade_id, counterparty, netting, tuple(trade_legs)))
    if not trades:
        raise UnsupportedInputError("term swap portfolio has no swaps")
    observed_all = parse_global_fixings(fixing_raw.decode("utf-8"))
    selected_indices = set(indices)
    observed = {key: value for key, value in observed_all.items() if key[0] in selected_indices}
    # Binding validates every required pre-asof fixing, so extra source rows are
    # retained only for selected indices and never synthesized.
    source_hashes = tuple(sorted((name, sha256(content).hexdigest())
                                 for name, content in (("portfolioFile", raw),
                                                       ("fixingDataFile", fixing_raw))))
    if (portfolio_file.read_bytes() != raw or fixing_file.read_bytes() != fixing_raw
            or conventions_file.read_bytes() != conventions_raw):
        raise UnsupportedInputError("source term swap inputs changed during compilation")
    return OreTermSwapPortfolio(tuple(trades), tuple(cashflows), indices,
                                fixing_days, observed, source_hashes,
                                sha256(conventions_raw).hexdigest())
