"""Larger five-currency funding and treasury book on original raw ORE markets."""
from __future__ import annotations

from copy import deepcopy
from xml.etree import ElementTree as ET

from .cases import _load, _set, _stage
from .tough_cases import _funding_trade, _local


def nastier_book(source, *, multiple_netting_sets=False, alternate_ccs_pairs=False):
    """12 CCS plus 20 local fixed/Ibor swaps across all five model currencies."""
    swaps = _load(source/"MarketRisk/Input/portfolio_parsensi.xml")
    eur, usd = (swaps.find(f"Trade[@id='SWAP_{ccy}']") for ccy in ("EUR", "USD"))
    funding = _load(source/"Exposure/Input/portfolio_ccs.xml")
    plain = funding.find("Trade[@id='XCCY_Swap_EUR_USD']")
    reset = funding.find("Trade[@id='XCCY_Swap_EUR_USD_RESET']")
    spots = {}
    for line in (source/"Input/market_20160205.txt").read_text().splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] == "20160205" and fields[1].startswith("FX/RATE/EUR/"):
            spots[fields[1].split("/")[-1]] = float(fields[2])

    def bind(trade, group):
        # Five separate legal agreements across three credit counterparties:
        # two independent agreements each for A and B, one for C.
        if not multiple_netting_sets:
            return trade
        cp, net = (("CPTY_A", "CPTY_A"), ("CPTY_A", "CPTY_A_ALT"),
                   ("CPTY_B", "CPTY_B"), ("CPTY_B", "CPTY_B_ALT"),
                   ("CPTY_C", "CPTY_C"))[group]
        _set(trade, "Envelope/CounterParty", cp)
        _set(trade, "Envelope/NettingSetId", net)
        return trade

    # Different business dates, direction, nonreset/reset notional sizes and
    # basis. Explicit stub maturities and forward-start rows deliberately
    # exceed the original February/annual common-date book.
    funding_specs = (
        (plain, 51_300_000, "20160205", "20230205", 18, False, 0, "6M", "6M"),
        (reset, 46_700_000, "20160205", "20230205", 13, True, 0, "6M", "6M"),
        (plain, 73_400_000, "20160517", "20320119", -11, False, 1, "3M", "6M"),
        (reset, 28_500_000, "20160205", "20280207", 27, True, 1, "6M", "6M"),
        (reset, 17_600_000, "20160607", "20270607", -8, False, 2, "6M", "6M"),
        (plain, 14_200_000, "20160607", "20260607", 3, True, 2, "6M", "3M"),
        (plain, 11_800_000, "20160908", "20191209", 36, False, 3, "6M", "6M"),
        (reset, 9_300_000, "20160908", "20230908", 15, True, 3, "6M", "6M"),
        (plain, 26_500_000, "20170307", "20330307", 22, True, 4, "3M", "3M"),
        (reset, 31_100_000, "20160205", "20310205", 6, False, 4, "6M", "6M"),
        (plain, 2_350_000, "20160205", "20170605", -27, True, 0, "6M", "6M"),
        (reset, 7_250_000, "20160205", "20191205", 41, False, 1, "6M", "6M"),
    )
    # Non-USD funding pairs are a separate native-valid stretch, never
    # relabelled as supported EUR/USD. Use similarly sized EUR notionals.
    other_pairs = {2: ("GBP", 52_600_000), 6: ("CHF", 11_800_000),
                   8: ("JPY", 3_000_000_000)} if alternate_ccs_pairs else {}
    trades = []
    for i, (template, amount, start, end, spread, reverse, group, tenor_f, tenor_e) in enumerate(funding_specs):
        foreign, amount = other_pairs.get(i, ("USD", amount))
        # JPY LIBOR 3M is not in this simulation's selected index list;
        # stay with the configured 6M index for other-currency crosses.
        if foreign != "USD":
            tenor_f = "6M"
        name = f"Funding-{foreign}-{i+1:02}"
        trade = _funding_trade(template, name, "CPTY_A", foreign, amount, spots[foreign],
                               start, end, spread, reverse=reverse)
        for leg in trade.findall("./SwapData/LegData"):
            ccy = leg.findtext("Currency")
            tenor = tenor_e if ccy == "EUR" else tenor_f
            index = f"EUR-EURIBOR-{tenor}" if ccy == "EUR" else f"{ccy}-LIBOR-{tenor}"
            _set(leg, "FloatingLegData/Index", index)
            _set(leg, "ScheduleData/Rules/Tenor", tenor)
        trades.append(bind(trade, group))

    # Four local trades per currency, two near-offset pairs. Principals and
    # terms vary independently, while each pair remains within its legal net.
    # JPY notionals are sensibly scaled to millions of EUR market exposure.
    local_specs = {
        "EUR": ((19_700_000, 18_900_000, .0078, .0081, "20160209", "20280209"),
                (33_500_000, 31_800_000, .0101, .0098, "20170209", "20330209")),
        "USD": ((22_300_000, 21_100_000, .0230, .0224, "20160510", "20240510"),
                (42_700_000, 40_100_000, .0260, .0254, "20160711", "20310711")),
        "GBP": ((16_700_000, 15_200_000, .0147, .0151, "20160209", "20220209"),
                (19_300_000, 17_900_000, .0182, .0176, "20160809", "20320809")),
        "CHF": ((23_600_000, 22_000_000, -.0012, -.0010, "20160309", "20240309"),
                (25_700_000, 23_800_000, .0030, .0026, "20170911", "20330911")),
        "JPY": ((2_250_000_000, 2_100_000_000, .0005, .0007, "20160309", "20260309"),
                (3_700_000_000, 3_350_000_000, .0043, .0040, "20170612", "20330612")),
    }
    for group, (ccy, pairs) in enumerate(local_specs.items()):
        template = usd if ccy == "USD" else eur
        for pair, (pay_amount, rec_amount, pay_rate, rec_rate, start, end) in enumerate(pairs, 1):
            for direction, amount, rate, payer in (("Pay", pay_amount, pay_rate, True),
                                                   ("Rec", rec_amount, rec_rate, False)):
                trade = _local(template, f"Treasury-{ccy}-{pair}-{direction}", "CPTY_A",
                               ccy, amount, rate, start, end, payer)
                if ccy == "JPY":
                    floating = next(leg for leg in trade.findall("./SwapData/LegData")
                                    if leg.findtext("LegType") == "Floating")
                    _set(floating, "FloatingLegData/Index", "JPY-LIBOR-6M")
                trades.append(bind(trade, group))
    return tuple(sorted(trades, key=lambda trade: trade.get("id")))


def stage_nastier_book(source, root, *, multiple_netting_sets=False, alternate_ccs_pairs=False,
                       active_csa=False, samples=512, seed=1597):
    assert not (active_csa and multiple_netting_sets)
    trades = nastier_book(source, multiple_netting_sets=multiple_netting_sets,
                          alternate_ccs_pairs=alternate_ccs_pairs)
    case = _stage(source, root, "ccs", trades,
                  analytics=("npv", "cashflow", "simulation", "xva"), seed=seed)
    model_path = case/"Input/simulation_ccs.xml"
    model = _load(model_path)
    _set(model, "Parameters/Samples", samples)
    ET.ElementTree(model).write(model_path)
    net_path = case/"Input/netting.xml"
    netting = _load(net_path)
    for node in tuple(netting.findall("NettingSet")):
        assert node.findtext("ActiveCSAFlag") == "false"
        _set(node, "CSADetails/MarginPeriodOfRisk", "0W")
        nid = node.findtext("NettingSetId")
        if multiple_netting_sets and nid in {"CPTY_A", "CPTY_B"}:
            additional = deepcopy(node)
            _set(additional, "NettingSetId", f"{nid}_ALT")
            netting.append(additional)
        if active_csa and nid == "CPTY_A":
            _set(node, "ActiveCSAFlag", "true")
            _set(node, "CSADetails/ThresholdPay", 1_250_000)
            _set(node, "CSADetails/ThresholdReceive", 750_000)
            _set(node, "CSADetails/MinimumTransferAmountPay", 100_000)
            _set(node, "CSADetails/MinimumTransferAmountReceive", 200_000)
            _set(node, "CSADetails/MarginPeriodOfRisk", "2W")
    ET.ElementTree(netting).write(net_path)
    if active_csa:
        # Source ExposureWithCollateral/ore_mpor.xml uses Symmetric with a
        # normal simulation grid; NoLag requires explicit close-out dates.
        entrypoint = case/"Input/ore.xml"
        config = _load(entrypoint)
        xva = config.find("./Analytics/Analytic[@type='xva']")
        ET.SubElement(xva, "Parameter", name="calculationType").text = "Symmetric"
        ET.ElementTree(config).write(entrypoint)
    return case, trades
