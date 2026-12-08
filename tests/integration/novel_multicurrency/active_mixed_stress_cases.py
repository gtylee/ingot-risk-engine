"""Progressive active CSA stress books drawn from genuine ORE source definitions."""
from __future__ import annotations

from decimal import Decimal
from xml.etree import ElementTree as ET

from .cases import _load, _set
from .gross_offset_cases import NETS, stage_stress
from .tough_capfra_cases import fra_book


def stage_active_mixed(source, root, *, variant, samples=4, seed=2939):
    """Keep distinct legal netting agreements, not just product diversity.

    All variants use unchanged pinned market data, conventions, model recipes
    and ordinary pricing-engine definitions. New trade terms come from the
    existing independent stress generators. The active CSA fixture binds
    two EUR agreements and distinct USD/GBP agreements under shared obligors.
    """
    if variant not in {"swaps16", "linear16", "exercise32"}:
        raise ValueError("unknown active mixed stress variant")
    case, book = stage_stress(source, root, samples=samples, seed=seed,
                             subset="swaps" if variant == "swaps16" else "mixed",
                             active_csa=True)
    by_id = {t.get("id"): t for t in book}

    def paired(prefix, indices):
        return tuple(by_id[f"{prefix}-{i:02}-{side}"] for i in indices for side in (0, 1))

    def ccs(indices):
        return tuple(by_id[f"CCS-{('USD','GBP','CHF','JPY')[i%4]}-{i:02}-{side}"]
                     for i in indices for side in (0, 1))

    def short_fras():
        money = {t.get("id"): t for t in fra_book(source)}
        selected = (money["F-EUR-Long"], money["F-GBP-Short"])
        for trade, group in zip(selected, (2, 3), strict=True):
            cp, net, _, _ = NETS[group]
            _set(trade, "Envelope/CounterParty", cp)
            _set(trade, "Envelope/NettingSetId", net)
        return selected

    if variant == "swaps16":
        trades = (*paired("IRS", (0, 1, 2, 4)), *ccs(range(4)))
    elif variant == "linear16":
        trades = (*paired("IRS", (0, 1, 4)), *ccs(range(2)),
                  *paired("FX", (0,)), *paired("Collar-USD", (0,)), *short_fras())
    else:
        trades = (*paired("IRS", range(5)), *ccs(range(4)),
                  *paired("FX", range(2)), *paired("Collar-USD", range(2)),
                  *short_fras(), *paired("Exercise", range(2)))

    # The gross-offset generator uses high thresholds and near-perfect
    # hedges; a small slice could never call margin. Create economically
    # distinct residuals, preserving matched reset foreign amounts and
    # splitting one exact hedge across different legal agreements.
    scales = {"CCS-USD-00-1": "0.71", "CCS-GBP-01-1": "0.77",
              "CCS-CHF-02-1": "0.63", "CCS-JPY-03-1": "0.69",
              "IRS-04-1": "0.83", "FX-00-1": "0.72",
              "Collar-USD-00-1": "0.80"}
    for trade in trades:
        identifier = trade.get("id")
        if identifier == "IRS-01-1":
            cp, net, _, _ = NETS[3]
            _set(trade, "Envelope/CounterParty", cp)
            _set(trade, "Envelope/NettingSetId", net)
        if identifier in scales:
            ratio = Decimal(scales[identifier])
            fields = (*trade.findall(".//Notionals/Notional"),
                      *trade.findall(".//FXReset/ForeignAmount"),
                      *trade.findall(".//FxForwardData/BoughtAmount"),
                      *trade.findall(".//FxForwardData/SoldAmount"))
            assert fields
            for amount in fields:
                amount.text = format(Decimal(amount.text) * ratio, "f")
    # Daily bilateral cash CSA, direction-specific threshold/MTA and
    # remuneration spread, native positive MPOR, actually binding at this
    # book size. No tuning to a target output.
    net_path = case / "Input/netting.xml"
    definitions = _load(net_path)
    for i, (_, net, ccy, _) in enumerate(NETS[:4]):
        details = definitions.find(f"NettingSet[NettingSetId='{net}']/CSADetails")
        unit = {"EUR": 1., "USD": 1.1, "GBP": .8}[ccy]
        for field, amount in (("ThresholdPay", 15000 + 5000*i),
                              ("ThresholdReceive", 10000 + 3000*i),
                              ("MinimumTransferAmountPay", 2500),
                              ("MinimumTransferAmountReceive", 3500)):
            _set(details, field, round(amount*unit))
        _set(details, "CollateralCompoundingSpreadPay", .0001*(i+1))
        _set(details, "CollateralCompoundingSpreadReceive", .00015*(i+1))
    ET.ElementTree(definitions).write(net_path)
    trades = tuple(sorted(trades, key=lambda t: t.get("id")))
    assert len(trades) == (32 if variant == "exercise32" else 16)
    assert len({t.get("id") for t in trades}) == len(trades)
    assert {t.findtext("Envelope/NettingSetId") for t in trades} == {n[1] for n in NETS}
    # No output-based inputs; each portfolio is a coherent set of new terms.
    portfolio = ET.Element("Portfolio")
    portfolio.extend(trades)
    ET.ElementTree(portfolio).write(case / "Input/book.xml", encoding="utf-8")
    return case, trades
