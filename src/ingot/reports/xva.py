"""ORE-format XVA report for explicit computed rows."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ingot.reports.schema import csv_report, currency, format_number, name, number


XVA_FIELDS = ("CVA", "DVA", "FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP", "FBAexAllSP",
              "FCAexAllSP", "COLVA", "MVA", "OurKVACCR", "TheirKVACCR", "OurKVACVA",
              "TheirKVACVA", "CollateralFloor", "AllocatedCVA", "AllocatedDVA",
              "BaselEPE", "BaselEEPE")
TRADE_ABSENT = frozenset(("COLVA", "MVA", "OurKVACCR", "TheirKVACCR", "OurKVACVA",
                         "TheirKVACVA", "CollateralFloor"))


@dataclass(frozen=True, slots=True)
class XvaRow:
    """One report row; ``None`` is serialized as ORE's explicit ``#N/A``."""

    trade_id: str | None
    netting_set_id: str
    currency: str
    allocation_method: str
    values: Mapping[str, float | None]


def render_xva(reporting_currency: str, rows: Sequence[XvaRow]) -> str:
    reporting_currency = currency(reporting_currency)
    if not rows:
        raise ValueError("XVA report needs computed rows")
    output: list[tuple[str, ...]] = []
    current_net: str | None = None
    seen_nets: set[str] = set()
    seen_trades: set[str] = set()
    for row in rows:
        if not isinstance(row, XvaRow) or currency(row.currency) != reporting_currency:
            raise ValueError("XVA row currency does not match report currency")
        net = name(row.netting_set_id, "netting set")
        trade = name(row.trade_id, "trade id") if row.trade_id is not None else None
        if set(row.values) != set(XVA_FIELDS):
            raise ValueError("XVA row must provide every schema field explicitly")
        if trade is None:
            if net in seen_nets:
                raise ValueError("duplicate netting set XVA row")
            seen_nets.add(net)
            current_net = net
        elif current_net != net or trade in seen_trades:
            raise ValueError("trade XVA rows must follow their netting row and be unique")
        else:
            seen_trades.add(trade)
        values = []
        for field in XVA_FIELDS:
            value = row.values[field]
            if value is None and trade is not None and field not in TRADE_ABSENT:
                raise ValueError(f"{field} absence is unsupported for this XVA row")
            if trade is not None and field in TRADE_ABSENT and value is not None:
                raise ValueError(f"{field} is unavailable on trade XVA rows")
            if value is not None:
                number(value, field, nonnegative=(field in {"CVA", "DVA", "BaselEPE", "BaselEEPE"}
                            or (field in {"AllocatedCVA", "AllocatedDVA"}
                                and row.allocation_method != "Marginal")))
            values.append(format_number(value, 2))
        method = name(row.allocation_method, "allocation method")
        output.append((trade or "", net, *values[:17], method, *values[17:]))
    columns = ("TradeId", "NettingSetId", *XVA_FIELDS[:17], "AllocationMethod", *XVA_FIELDS[17:])
    return csv_report(columns, output)
