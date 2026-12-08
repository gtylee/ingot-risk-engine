"""Native ORE Products market: source-backed fourteen-currency linear book."""
from __future__ import annotations

import csv
import shutil
from xml.etree import ElementTree as ET

from .cases import _load, _set


# All named forwarding indices are present in Products/Input/todaysmarket.xml.
# These are contractual choices, not inferred market quotes. The product
# example supplies different term/overnight families for different currencies.
RATES = {
    "AUD": ("AUD-BBSW-3M", "3M", "A365", "0.042"),
    "CAD": ("CAD-CORRA", "6M", "A365", "0.035"),
    "CHF": ("CHF-SARON", "6M", "A360", "0.009"),
    "CLP": ("CLP-CAMARA", "6M", "A360", "0.052"),
    "CNY": ("CNY-REPOFIX-7D", "7D", "A365", "0.025"),
    "CZK": ("CZK-PRIBOR-3M", "3M", "A360", "0.037"),
    "EUR": ("EUR-EURIBOR-6M", "6M", "A360", "0.028"),
    "GBP": ("GBP-SONIA", "6M", "A365", "0.043"),
    "HKD": ("HKD-HIBOR-3M", "3M", "A365", "0.039"),
    "JPY": ("JPY-TONAR", "6M", "A365", "0.008"),
    "MXN": ("MXN-TIIE-28D", "28D", "A360", "0.093"),
    "NOK": ("NOK-NIBOR-3M", "3M", "A360", "0.044"),
    "SEK": ("SEK-STIBOR-3M", "3M", "A360", "0.027"),
    "USD": ("USD-SOFR", "6M", "A360", "0.046"),
}


def _trade(tid, typ, cp):
    node = ET.Element("Trade", id=tid)
    ET.SubElement(node, "TradeType").text = typ
    envelope = ET.SubElement(node, "Envelope")
    ET.SubElement(envelope, "CounterParty").text = cp
    ET.SubElement(envelope, "NettingSetId").text = cp
    return node


def _local_swap(tid, ccy, index, period, dc, fixed, amount, start, end, pay_fixed, cp):
    trade = _trade(tid, "Swap", cp)
    data = ET.SubElement(trade, "SwapData")
    for is_fixed in (True, False):
        leg = ET.SubElement(data, "LegData")
        for name, value in (("LegType", "Fixed" if is_fixed else "Floating"),
                            ("Payer", str(pay_fixed if is_fixed else not pay_fixed).lower()),
                            ("Currency", ccy)):
            ET.SubElement(leg, name).text = value
        ET.SubElement(ET.SubElement(leg, "Notionals"), "Notional").text = str(amount)
        ET.SubElement(leg, "DayCounter").text = dc
        ET.SubElement(leg, "PaymentConvention").text = "MF"
        if is_fixed:
            fixed_node = ET.SubElement(leg, "FixedLegData")
            ET.SubElement(ET.SubElement(fixed_node, "Rates"), "Rate").text = fixed
        else:
            floating = ET.SubElement(leg, "FloatingLegData")
            ET.SubElement(floating, "Index").text = index
            ET.SubElement(ET.SubElement(floating, "Spreads"), "Spread").text = "0"
        schedule = ET.SubElement(ET.SubElement(leg, "ScheduleData"), "Rules")
        # Explicit shared TARGET payment calendar for cross-border
        # treasury contracts. Index fixing calendars remain native named.
        for name, value in (("StartDate", start), ("EndDate", end),
                            ("Tenor", "6M" if is_fixed else period), ("Calendar", "TARGET"),
                            ("Convention", "MF"), ("TermConvention", "MF"), ("Rule", "Forward")):
            ET.SubElement(schedule, name).text = value
    return trade


def _fx_forward(tid, foreign, eur_amount, foreign_amount, end, buy_eur, cp):
    trade = _trade(tid, "FxForward", cp)
    data = ET.SubElement(trade, "FxForwardData")
    buy_ccy, sell_ccy = ("EUR", foreign) if buy_eur else (foreign, "EUR")
    bought, sold = (eur_amount, foreign_amount) if buy_eur else (foreign_amount, eur_amount)
    for name, value in (("ValueDate", end), ("BoughtCurrency", buy_ccy), ("BoughtAmount", bought),
                        ("SoldCurrency", sell_ccy), ("SoldAmount", sold)):
        ET.SubElement(data, name).text = str(value)
    return trade


def products_book(source, *, mode="mixed", currencies=None):
    """Create new obligations only; all market data remain untouched.
    
    The source CSV contains two EUR/USD spot entries. Use the first merely
    to size the contractual amount; neither market quote is edited or removed.
    """
    spots = {"EUR": 1.0}
    with (source/"marketdata.csv").open(newline="") as stream:
        for asof, key, value in csv.reader(stream):
            if asof == "2025-02-10" and key.startswith("FX/RATE/EUR/"):
                spots.setdefault(key.split("/")[-1], float(value))
    assert set(RATES) <= set(spots)
    selected = set(currencies) if currencies is not None else set(RATES)
    assert selected <= set(RATES)
    trades = []
    for i, ccy in enumerate(sorted(RATES)):
        if ccy not in selected:
            continue
        index, period, dc, fixed = RATES[ccy]
        cp = ("TREASURY_A", "TREASURY_B", "TREASURY_C")[i % 3]
        # Varied contractual size, direction, and maturity; source spot
        # only sizes currency notionals into comparable EUR exposure.
        eur_amount = 2_000_000 + 375_000*i
        local_amount = round(eur_amount * spots[ccy], 2)
        if mode in {"mixed", "rates"}:
            # Front starts lie after source as-of. CNY 7D and MXN 28D
            # shorter dates avoid thousands of unnecessary cashflow rows.
            year = 2026 if ccy in {"CNY", "MXN"} else 2027 + (i % 4)
            trades.append(_local_swap(f"Rates-{ccy}", ccy, index, period, dc, fixed,
                local_amount, "2025-03-17", f"{year}-09-17", i % 2 == 0, cp))
        if ccy != "EUR" and mode in {"mixed", "fx"}:
            premium = 1 + .001*(1+i)
            foreign_amount = round(eur_amount * spots[ccy] * premium, 2)
            trades.append(_fx_forward(f"FX-EUR-{ccy}", ccy, eur_amount, foreign_amount,
                f"202{6+i % 3}-11-17", i % 2 != 0, cp))
    return tuple(sorted(trades, key=lambda t: t.get("id")))


def stage_products_book(source, root, *, mode="mixed", currencies=None, normalize_csv=False,
                        request_additional=True, narrow_linear=False):
    """Native raw Products market; only portfolio and requested reports change."""
    case = root/"Examples/Case"
    case.mkdir(parents=True)
    shutil.copytree(source, case/"Input")
    trades = products_book(source, mode=mode, currencies=currencies)
    portfolio = ET.Element("Portfolio")
    portfolio.extend(trades)
    ET.ElementTree(portfolio).write(case/"Input/portfolio.xml", encoding="utf-8")
    config = _load(case/"Input/ore.xml")
    _set(config, "Setup/Parameter[@name='outputPath']", "Output")
    _set(config, "Setup/Parameter[@name='buildFailedTrades']", "false")
    for analytic in config.findall("Analytics/Analytic"):
        _set(analytic, "Parameter[@name='active']", "Y" if analytic.get("type") in {"npv", "cashflow"} else "N")
        if analytic.find("Parameter[@name='baseCurrency']") is not None:
            _set(analytic, "Parameter[@name='baseCurrency']", "EUR")
    if not request_additional:
        # Isolate economic NPV/cashflows from optional companion reports
        # unsupported on the ordinary CLI. No financial term is changed.
        npv = config.find("./Analytics/Analytic[@type='npv']")
        for name in ("additionalResults", "additionalResultsReportPrecision"):
            node = npv.find(f"Parameter[@name='{name}']")
            if node is not None:
                npv.remove(node)
    if narrow_linear:
        assert not request_additional
        # Source role projection only: deterministic rates/FX consume none
        # of the inflation/equity/vol/credit role objects. Keep the exact
        # yield/discount/index/spot references and curve recipes. Validate
        # this separate scope against native reports, not assume equivalence.
        markets = config.find("Markets")
        for node in tuple(markets):
            if node.get("name") != "pricing":
                markets.remove(node)
        original_market = _load(case/"Input/todaysmarket.xml")
        relevant = {"DiscountingCurves", "YieldCurves", "IndexForwardingCurves", "FxSpots"}
        for node in tuple(original_market):
            if node.tag == "Configuration":
                for selector in tuple(node):
                    if selector.tag[:-2] not in relevant:
                        node.remove(selector)
            elif node.tag not in relevant:
                original_market.remove(node)
        ET.ElementTree(original_market).write(case/"Input/todaysmarket-linear.xml")
        _set(config, "Setup/Parameter[@name='marketConfigFile']", "todaysmarket-linear.xml")
        if mode == "fx":
            _set(config, "Analytics/Analytic[@type='cashflow']/Parameter[@name='active']", "N")
    if normalize_csv:
        # Optional serialization-only audit. Same ordered fields/decimal
        # strings, no quote or fixing values added, removed, or changed.
        for name in ("marketdata", "fixings"):
            with (source/f"{name}.csv").open(newline="") as stream:
                rows = list(csv.reader(stream))
            assert all(len(row) == 3 or (len(row) == 1 and row[0].startswith("#")) for row in rows)
            destination = case/"Input"/f"{name}.txt"
            # ORE accepts ISO and compact dates. Only the market quote date
            # spelling changes here to the current INGOT reader's format.
            lines = []
            for row in rows:
                if len(row) == 1:
                    lines.append(row[0])
                else:
                    qdate = row[0].replace("-", "") if name == "marketdata" else row[0]
                    lines.append(" ".join((qdate, row[1], row[2])))
            destination.write_text("\n".join(lines)+"\n")
            field = "marketDataFile" if name == "marketdata" else "fixingDataFile"
            _set(config, f"Setup/Parameter[@name='{field}']", destination.name)
    ET.ElementTree(config).write(case/"Input/ore.xml", encoding="utf-8")
    return case, trades


def old_six_currency_book(source, *, mode="rates", only_sek=False):
    """Same-date 2016 source adds SEK6M and EURSEK explicitly, no new quotes."""
    from .cases import _forward
    from .tough_cases import _local
    root = _load(source/"MarketRisk/Input/portfolio_parsensi.xml")
    eur, usd = (root.find(f"Trade[@id='SWAP_{ccy}']") for ccy in ("EUR", "USD"))
    forward = root.find("Trade[@id='FXFWD_EURUSD_10Y']")
    spots = {"EUR": 1.0}
    for line in (source/"Input/market_20160205.txt").read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == "20160205" and fields[1].startswith("FX/RATE/EUR/"):
            spots[fields[1].split("/")[-1]] = float(fields[2])
    # These source term indices are the genuine 2016 roles; SEK6M is a
    # directly quoted single-curve unsecured market (not an invented SEK OIS).
    rates = {"EUR": .0095, "USD": .0205, "GBP": .0165, "CHF": -.0012,
             "JPY": .0024, "SEK": .0125}
    trades = []
    for i, (ccy, rate) in enumerate(sorted(rates.items())):
        if only_sek and ccy != "SEK":
            continue
        n = round((4_000_000 + 630_000*i)*spots[ccy], 2)
        if mode == "rates":
            for suffix, amount, fixed, payer in (("Pay", n, rate, True),
                                                  ("Rec", n*.87, rate+.0004, False)):
                template = usd if ccy == "USD" else eur
                trade = _local(template, f"Old-{ccy}-{suffix}", "CPTY_A", ccy,
                    amount, fixed, "20160405", f"202{1+i%3}0405", payer)
                for leg in trade.findall("SwapData/LegData"):
                    if leg.findtext("LegType") == "Floating" and ccy in {"JPY", "SEK"}:
                        index, tenor = ("JPY-LIBOR-6M", "6M") if ccy == "JPY" else ("SEK-STIBOR-6M", "6M")
                        _set(leg, "FloatingLegData/Index", index)
                        _set(leg, "ScheduleData/Rules/Tenor", tenor)
                trades.append(trade)
        elif ccy != "EUR":
            foreign = (ccy, n)
            base = ("EUR", round(n/spots[ccy]*(1-.002*(i+1)), 2))
            bought, sold = (base, foreign) if i%2 else (foreign, base)
            trades.append(_forward(forward, f"Old-FX-EUR-{ccy}", "CPTY_A", bought, sold,
                                   f"201{7+i%3}-09-05"))
    return tuple(sorted(trades, key=lambda t: t.get("id")))


def stage_old_six_currency_book(source, root, *, mode="rates", only_sek=False, explicit_self_discount=False,
                                explicit_sek_fx=False):
    from .cases import _stage
    trades = old_six_currency_book(source, mode=mode, only_sek=only_sek)
    case = _stage(source, root, "risk", trades, base="SEK" if only_sek and mode=="rates" else "EUR",
                  analytics=("npv", "cashflow") if mode=="rates" else ("npv",))
    config_file = case.parent/"Input/todaysmarket.xml"
    market = _load(config_file)
    config = market.find("./Configuration[@id='collateral_inccy']")
    selected = config.findtext("DiscountingCurvesId")
    assert selected == "ois"
    discount = market.find(f"./DiscountingCurves[@id='{selected}']")
    ET.SubElement(discount, "DiscountingCurve", currency="SEK").text = "Yield/SEK/SEK6M"
    indices = market.find("./IndexForwardingCurves[@id='default']")
    ET.SubElement(indices, "Index", name="SEK-STIBOR-6M").text = "Yield/SEK/SEK6M"
    fx = market.find("./FxSpots[@id='default']")
    ET.SubElement(fx, "FxSpot", pair="EURSEK").text = "FX/EUR/SEK"
    ET.ElementTree(market).write(config_file)
    if explicit_self_discount:
        # ORE's original empty DiscountCurve is a single-curve bootstrap.
        # Make the self dependency explicit as a separate native-proven
        # source configuration equivalent; do not supply a new rate.
        curve_path = case.parent/"Input/curveconfig.xml"
        curves = _load(curve_path)
        selected_curve = next(c for c in curves.findall("./YieldCurves/YieldCurve")
                              if c.findtext("CurveId") == "SEK6M")
        assert not (selected_curve.findtext("DiscountCurve") or "").strip()
        _set(selected_curve, "DiscountCurve", "SEK6M")
        ET.ElementTree(curves).write(curve_path)
    if explicit_sek_fx:
        # Pinned getFxIndexConventions() fallback for EUR/SEK is two
        # business days, joined currency calendars, Following. Represent
        # that exact native default explicitly rather than invent an FX
        # rate; prove equivalence in a separate fresh native comparison.
        convention_path = case.parent/"Input/conventions.xml"
        conventions = _load(convention_path)
        node = ET.SubElement(conventions, "FX")
        for name, value in (("Id", "FX-GENERIC-EUR-SEK"), ("SpotDays", "2"),
                ("SourceCurrency", "EUR"), ("TargetCurrency", "SEK"),
                ("PointsFactor", "10000"), ("AdvanceCalendar", "EUR,SEK"),
                ("SpotRelative", "true")):
            ET.SubElement(node, name).text = value
        ET.ElementTree(conventions).write(convention_path)
    return case, trades
