"""A deterministic, genuinely new mixed swap book on pinned raw ORE markets."""
from __future__ import annotations

from xml.etree import ElementTree as ET

from .cases import _load, _named, _set, _swap, _stage


def _funding_trade(template, trade_id, cp, foreign, amount, eur_to_foreign,
                   start, end, spread_bp, *, reverse=False):
    # Match principal amounts using today's unchanged source cross spot.
    # A quoted basis spread and future FX reset are contractual, not fitted.
    trade = _named(template, trade_id, cp)
    for leg in trade.findall("SwapData/LegData"):
        old_ccy = leg.findtext("Currency")
        if old_ccy == "USD":
            _set(leg, "Currency", foreign)
            _set(leg, "FloatingLegData/Index", f"{foreign}-LIBOR-6M")
            # The source coupon lag follows the selected named index.
            if foreign == "GBP":
                _set(leg, "FloatingLegData/FixingDays", 0)
            principal = amount
            basis = 0
        else:
            principal = amount / eur_to_foreign
            basis = spread_bp
        _set(leg, "Notionals/Notional", f"{principal:.8f}")
        if leg.find("Notionals/FXReset") is not None:
            # The pinned explicit reset convention is EUR/USD.
            assert foreign == "USD"
            _set(leg, "Notionals/FXReset/ForeignAmount", amount)
        _set(leg, "FloatingLegData/Spreads/Spread", f"{basis/10000:.6f}")
        _set(leg, "ScheduleData/Rules/StartDate", start)
        _set(leg, "ScheduleData/Rules/EndDate", end)
        if reverse:
            _set(leg, "Payer", str(leg.findtext("Payer") != "true").lower())
    return trade


def _local(template, trade_id, cp, ccy, amount, rate, start, end, pay):
    trade = _swap(template, trade_id, cp, ccy, amount, rate, start, end, pay_fixed=pay)
    for leg in trade.findall("SwapData/LegData"):
        # A single explicit contractual calendar, and a local standard index.
        # GBP uses UK via the common fixture helper. CHF trades use TARGET
        # payment dates (a valid explicit cross-border contract convention).
        if ccy == "USD":
            _set(leg, "ScheduleData/Rules/Calendar", "US")
        if ccy == "CHF" and leg.findtext("LegType") == "Floating":
            _set(leg, "FloatingLegData/Index", "CHF-LIBOR-6M")
    return trade


def tough_book(source, *, multiple_netting_sets=False, include_non_usd_ccs=False,
               shared_distinct_resets=False):
    """Six CCS and nine IRS, including near-offset pairs within each group."""
    swaps = _load(source/"MarketRisk/Input/portfolio_parsensi.xml")
    ccs = _load(source/"Exposure/Input/portfolio_ccs.xml")
    eur, usd = (swaps.find(f"Trade[@id='SWAP_{ccy}']") for ccy in ("EUR", "USD"))
    plain = ccs.find("Trade[@id='XCCY_Swap_EUR_USD']")
    reset = ccs.find("Trade[@id='XCCY_Swap_EUR_USD_RESET']")
    spots = {}
    for line in (source/"Input/market_20160205.txt").read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == "20160205" and fields[1].startswith("FX/RATE/EUR/"):
            spots[fields[1].split("/")[-1]] = float(fields[2])

    a, b, c = ("CPTY_A", "CPTY_B", "CPTY_C") if multiple_netting_sets else ("CPTY_A",)*3
    funding = (
        (plain, "Funding-USD-01", a, "USD", 21_500_000, "20160205", "20210805", 18, False),
        (reset, "Funding-USD-02", a, "USD", 17_300_000, "20160205", "20240205", 9, True),
        (plain, "Funding-GBP-03", b, "GBP", 9_800_000, "20160505", "20220505", 21, False),
        (plain, "Funding-GBP-04", b, "GBP", 7_200_000, "20160805", "20200805", 11, True),
        (plain, "Funding-CHF-05", c, "CHF", 14_600_000, "20160307", "20270307", -5, False),
        (reset if shared_distinct_resets else plain, "Funding-USD-06", c, "USD", 8_700_000, "20160205", "20190205", 25, True),
    )
    locals_ = (
        (eur, "Treasury-EUR-Pay", a, "EUR", 12_800_000, .0083, "20160209", "20240209", True),
        (eur, "Treasury-EUR-Receive", a, "EUR", 12_000_000, .0087, "20160209", "20240209", False),
        (usd, "Treasury-USD-01", a, "USD", 9_200_000, .0171, "20160510", "20210510", True),
        (eur, "Treasury-GBP-Pay", b, "GBP", 10_900_000, .0151, "20160209", "20220209", True),
        (eur, "Treasury-GBP-Receive", b, "GBP", 10_300_000, .0155, "20160209", "20220209", False),
        (eur, "Treasury-EUR-02", b, "EUR", 4_400_000, .0054, "20160809", "20260809", False),
        (eur, "Treasury-CHF-Pay", c, "CHF", 16_300_000, .0008, "20160309", "20240309", True),
        (eur, "Treasury-CHF-Receive", c, "CHF", 15_000_000, .0011, "20160309", "20240309", False),
        (usd, "Treasury-USD-02", c, "USD", 6_700_000, .0194, "20160209", "20230209", False),
    )
    if not include_non_usd_ccs:
        # Keep all fifteen contracts and four local IRS currencies while
        # isolating the current supported EUR/USD CCS pair boundary.
        funding = tuple((template, name, cp, foreign, amount, start, end, basis, reverse)
            if foreign == "USD" else
            (template, name.replace(foreign, "USD"), cp, "USD", amount,
             start, end, basis, reverse)
            for template, name, cp, foreign, amount, start, end, basis, reverse in funding)
    trades = [
        _funding_trade(template, name, cp, currency, amount, spots[currency],
                       start, end, basis, reverse=reverse)
        for template, name, cp, currency, amount, start, end, basis, reverse in funding
    ] + [_local(*spec) for spec in locals_]
    return tuple(sorted(trades, key=lambda trade: trade.get("id")))


def stage_tough_book(source, root, *, multiple_netting_sets=False,
                     include_non_usd_ccs=False, shared_distinct_resets=False,
                     samples=256, seed=617):
    trades = tough_book(source, multiple_netting_sets=multiple_netting_sets,
                        include_non_usd_ccs=include_non_usd_ccs,
                        shared_distinct_resets=shared_distinct_resets)
    case = _stage(source, root, "ccs", trades,
                  analytics=("npv", "cashflow", "simulation", "xva"), seed=seed)
    model_path = case/"Input/simulation_ccs.xml"
    model = _load(model_path)
    _set(model, "Parameters/Samples", samples)
    ET.ElementTree(model).write(model_path)
    # All sets are deliberately unsecured in this comparison. A/B/C use the
    # original selected counterparties and credit curves, with 0W MPOR.
    net_path = case/"Input/netting.xml"
    netting = _load(net_path)
    for node in netting.findall("NettingSet"):
        assert node.findtext("ActiveCSAFlag") == "false"
        _set(node, "CSADetails/MarginPeriodOfRisk", "0W")
    ET.ElementTree(netting).write(net_path)
    return case, trades
