"""Fresh, economically changed portfolio evidence; not a replay of source examples.

Opt-in only: the native executable is a separate verification oracle. Every
native scenario starts from a fresh copy of the exact raw INGOT inputs. Known
unsupported scopes are explicitly xfailed *after* checking native can price
all contracts; unexpected errors or mismatches fail rather than count as passes.
"""
from __future__ import annotations

import csv
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from time import monotonic
from xml.etree import ElementTree as ET

import pytest

PIN = "bf423b2bfe863914618ff8062a28c58038a0d0ab"
ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(os.environ.get("INGOT_PINNED_ENGINE_SOURCE", Path.home()/"Documents/Engine"))
ORACLE = Path(os.environ.get("INGOT_ORE_EXECUTABLE", SOURCE/"build/apple-make-relwithdebinfo-arm64/App/ORE"))


@pytest.fixture(scope="module")
def original_sources(tmp_path_factory):
    if not ORACLE.is_file():
        pytest.skip("native ORE executable unavailable")
    if subprocess.run(["git", "-C", str(SOURCE), "cat-file", "-e", f"{PIN}^{{commit}}"],
                      capture_output=True).returncode:
        pytest.skip("pinned ORE source unavailable")
    raw = subprocess.check_output(["git", "-C", str(SOURCE), "archive", PIN,
                                   "Examples/Input", "Examples/MarketRisk/Input",
                                   "Examples/Exposure/Input"])
    root = tmp_path_factory.mktemp("pinned-raw-inputs")
    with tarfile.open(fileobj=BytesIO(raw), mode="r:") as archive:
        archive.extractall(root, filter="data")
    return root/"Examples"


def _load(path):
    return ET.parse(path).getroot()


def _set(node, path, value):
    item = node.find(path)
    assert item is not None, path
    item.text = str(value)


def _named(template, name, counterparty):
    trade = deepcopy(template)
    trade.set("id", name)
    _set(trade, "Envelope/CounterParty", counterparty)
    _set(trade, "Envelope/NettingSetId", counterparty)
    return trade


def _swap(template, name, cp, ccy, notional, fixed, start, end, *, pay_fixed):
    trade = _named(template, name, cp)
    for leg in trade.findall("SwapData/LegData"):
        is_fixed = leg.findtext("LegType") == "Fixed"
        _set(leg, "Currency", ccy)
        _set(leg, "Notionals/Notional", notional)
        _set(leg, "Payer", str(pay_fixed if is_fixed else not pay_fixed).lower())
        _set(leg, "ScheduleData/Rules/StartDate", start)
        _set(leg, "ScheduleData/Rules/EndDate", end)
        if ccy == "GBP":
            # New sterling IRS; retain explicit 2-day coupon fixing lag from
            # source trade template, distinct from GBP LIBOR index's 0D lag.
            _set(leg, "ScheduleData/Rules/Calendar", "UK")
            _set(leg, "ScheduleData/Rules/Tenor", "6M")
            _set(leg, "DayCounter", "A365")
            if not is_fixed:
                _set(leg, "FloatingLegData/Index", "GBP-LIBOR-6M")
        if is_fixed:
            _set(leg, "FixedLegData/Rates/Rate", fixed)
    return trade


def _forward(template, name, cp, bought, sold, maturity):
    trade = _named(template, name, cp)
    data = trade.find("FxForwardData")
    for key, value in (("BoughtCurrency", bought[0]), ("BoughtAmount", bought[1]),
                       ("SoldCurrency", sold[0]), ("SoldAmount", sold[1]), ("ValueDate", maturity)):
        _set(data, key, value)
    return trade


def _ccs(template, name, scale, end, *, reverse=False):
    trade = _named(template, name, "CPTY_A")
    for leg in trade.findall("SwapData/LegData"):
        for n in leg.findall("Notionals/Notional") + leg.findall("Notionals/FXReset/ForeignAmount"):
            n.text = f"{float(n.text) * scale:.8f}"
        _set(leg, "ScheduleData/Rules/EndDate", end)
        if reverse:
            _set(leg, "Payer", str(leg.findtext("Payer") != "true").lower())
        if leg.find("FloatingLegData/Spreads/Spread") is not None:
            _set(leg, "FloatingLegData/Spreads/Spread",
                 "0.0012" if leg.findtext("Currency") == "EUR" else "0.0002")
    return trade


def _cap(template, name, cp, notional, strike, end, long_short):
    trade = _named(template, name, cp)
    data = trade.find("CapFloorData")
    _set(data, "LongShort", long_short)
    _set(data, "LegData/Notionals/Notional", notional)
    _set(data, "LegData/ScheduleData/Rules/StartDate", "20160209")
    _set(data, "LegData/ScheduleData/Rules/EndDate", end)
    _set(data, "Caps/Cap" if data.find("Caps/Cap") is not None else "Floors/Floor", strike)
    return trade


def _treasury(source):
    root = _load(source/"MarketRisk/Input/portfolio_parsensi.xml")
    def template(name):
        return root.find(f"Trade[@id='{name}']")
    eur = _swap(template("SWAP_EUR"), "Treasury-EUR", "CPTY_A", "EUR",
                7_500_000, .0085, "20160209", "20220209", pay_fixed=True)
    usd = _swap(template("SWAP_USD"), "Treasury-USD", "CPTY_B", "USD",
                11_200_000, .021, "20160209", "20240209", pay_fixed=False)
    gbp = _swap(template("SWAP_EUR"), "Treasury-GBP", "CPTY_A", "GBP",
                4_250_000, .0159, "20160209", "20210209", pay_fixed=False)
    fwd = template("FXFWD_EURUSD_10Y")
    return (eur, usd, gbp,
            _forward(fwd, "Hedge-EURUSD", "CPTY_B", ("EUR", 1_700_000),
                     ("USD", 1_960_000), "2019-05-07"),
            _forward(fwd, "Hedge-USDGBP", "CPTY_C", ("USD", 3_400_000),
                     ("GBP", 2_500_000), "2018-11-12"))


def _funding(source):
    root = _load(source/"Exposure/Input/portfolio_ccs.xml")
    return (_ccs(root.find("Trade[@id='XCCY_Swap_EUR_USD']"),
                 "Funding-NonReset", .17, "20200205"),
            _ccs(root.find("Trade[@id='XCCY_Swap_EUR_USD_RESET']"),
                 "Funding-Reset", .08, "20210205", reverse=True))


def _options(source):
    root = _load(source/"MarketRisk/Input/portfolio_parsensi.xml")
    return (_cap(root.find("Trade[@id='CAP_EUR']"), "Options-Cap", "CPTY_A",
                 2_400_000, .019, "20210209", "Long"),
            _cap(root.find("Trade[@id='FLOOR_EUR']"), "Options-Floor", "CPTY_C",
                 1_850_000, .003, "20220209", "Short"), _treasury(source)[1])


def _money_market(source):
    root = _load(source/"Exposure/Input/portfolio_fra.xml")
    fra = _named(root.find("Trade[@id='fra1']"), "MoneyMarket-FRA", "CPTY_A")
    data = fra.find("ForwardRateAgreementData")
    for key, value in (("Notional", 13_500_000), ("Strike", .002), ("StartDate", "2016-11-07"),
                       ("EndDate", "2017-05-08"), ("LongShort", "Short")):
        _set(data, key, value)
    return (fra, _swap(root.find("Trade[@id='averageOIS']"), "MoneyMarket-USD-OIS", "CPTY_B",
                       "USD", 9_000_000, .0098, "20160209", "20200209", pay_fixed=True))


def _stage(source, dst, kind, trades, *, base="EUR", analytics=("npv",), seed=None):
    """New trade terms on unchanged genuine ORE market/curve/convention data."""
    case = dst/"Examples/Case/Input"
    case.mkdir(parents=True)
    shutil.copytree(source/"Input", dst/"Examples/Input")
    if kind == "risk":
        config = _load(source/"MarketRisk/Input/ore_sensi.xml")
        # Shared ORE ordinary engine, not the sensitivity-template engine.
        shutil.copyfile(source/"Input/pricingengine.xml", case/"pricingengine.xml")
        _set(config, "Setup/Parameter[@name='marketConfigFile']", "../../Input/todaysmarket.xml")
        for p in config.findall("Markets/Parameter"):
            p.text = "collateral_inccy"
    else:
        exp = source/"Exposure/Input"
        config = _load(exp/f"ore_{kind}.xml")
        simname = "simulation_ccs.xml" if kind == "ccs" else "simulation.xml"
        model = _load(exp/simname)
        if seed is not None:
            _set(model, "Parameters/Samples", 64)
            _set(model, "Parameters/Seed", seed)
        ET.ElementTree(model).write(case/simname)
        shutil.copyfile(exp/"netting.xml", case/"netting.xml")
    if config.find("Setup/Parameter[@name='continueOnError']") is None:
        ET.SubElement(config.find("Setup"), "Parameter", name="continueOnError").text = "false"
    _set(config, "Setup/Parameter[@name='portfolioFile']", "book.xml")
    _set(config, "Setup/Parameter[@name='outputPath']", "Output")
    for a in config.findall("Analytics/Analytic"):
        _set(a, "Parameter[@name='active']", "Y" if a.get("type") in analytics else "N")
        if a.find("Parameter[@name='baseCurrency']") is not None:
            _set(a, "Parameter[@name='baseCurrency']", base)
    portfolio = ET.Element("Portfolio")
    portfolio.extend(trades)
    ET.ElementTree(portfolio).write(case/"book.xml", encoding="utf-8")
    ET.ElementTree(config).write(case/"ore.xml", encoding="utf-8")
    return case.parent


def _raw_hashes(case):
    raw = case.parent.parent
    return {str(p.relative_to(raw)): sha256(p.read_bytes()).hexdigest()
            for folder in (case/"Input", case.parent/"Input")
            for p in folder.rglob("*") if p.is_file()}


def _execute(case, *, native=False):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("INGOT_NATIVE_ORACLE", None)
    env.pop("PYTHONPATH", None)
    if not native:
        env["PYTHONPATH"] = str(ROOT/"src")
    command = ([str(ORACLE.resolve())] if native else [sys.executable, "-m", "ingot"]) + ["Input/ore.xml"]
    assert not (case/"Output").exists() and not (case/"ExpectedOutput").exists()
    start = monotonic()
    run = subprocess.run(command, cwd=case, env=env, capture_output=True, text=True, timeout=150)
    (case/"run.log").write_text(run.stdout + run.stderr)
    print(f"{case.parent.parent.name} {'native' if native else 'INGOT'}: "
          f"status {run.returncode}, {monotonic()-start:.3f}s")
    return run


def _pair(tmp_path, source, kind, trades, **settings):
    case = _stage(source, tmp_path/"ingot", kind, trades, **settings)
    shutil.copytree(tmp_path/"ingot", tmp_path/"native")
    native = tmp_path/"native/Examples/Case"
    assert _raw_hashes(case) == _raw_hashes(native)
    actual = _execute(case)
    expected = _execute(native, native=True)
    assert expected.returncode == 0, expected.stdout + expected.stderr
    assert set(_rows(native, "npv.csv", ("#TradeId",))) == {(t.get("id"),) for t in trades}, \
        "native oracle did not price every new trade"
    assert _raw_hashes(case) == _raw_hashes(native), "raw source was changed by execution"
    return case, native, actual


def _rows(case, filename, keys):
    with (case/"Output"/filename).open() as f:
        rows = list(csv.DictReader(f))
    result = {tuple(row[k] for k in keys): row for row in rows}
    assert len(result) == len(rows)
    return result


def _npv_compare(a, b, *, exclude=()):
    keys = ("#TradeId",)
    aa, bb = _rows(a, "npv.csv", keys), _rows(b, "npv.csv", keys)
    assert aa.keys() == bb.keys()
    errors = {}
    for key, x in aa.items():
        y = bb[key]
        assert x.keys() == y.keys()
        for col in ("#TradeId", "TradeType", "Maturity", "NpvCurrency", "BaseCurrency",
                    "NotionalCurrency", "NettingSet", "CounterParty"):
            assert x[col] == y[col]
        for col, tol in (("MaturityTime", 5.1e-7), ("Notional", .005001), ("Notional(Base)", .005001)):
            assert abs(float(x[col])-float(y[col])) <= tol
        errors[key[0]] = float(x["NPV(Base)"]) - float(y["NPV(Base)"])
        if key[0] not in exclude:
            assert abs(errors[key[0]]) <= 5.1e-7, (key, errors[key[0]])
            assert abs(float(x["NPV"])-float(y["NPV"])) <= 5.1e-7
    return errors


def _matching_cells(a, b, filename, keys, tolerances, *, filter_row=lambda _r: True):
    aa, bb = _rows(a, filename, keys), _rows(b, filename, keys)
    assert aa.keys() == bb.keys()
    for key, x in aa.items():
        assert x.keys() == bb[key].keys()
        if not filter_row(x):
            continue
        for col, actual in x.items():
            expected = bb[key][col]
            if actual == expected:
                continue
            assert col in tolerances, (filename, key, col, actual, expected)
            assert abs(float(actual) - float(expected)) <= tolerances[col], (filename, key, col, actual, expected)
    return aa, bb


FLOW_KEYS = ("#TradeId", "LegNo", "CashflowNo")
FLOW_TOL = {"Amount": .000051, "Notional": .000051, "AccruedAmount": .000051,
            "Coupon": 5.1e-11, "Accrual": 5.1e-11, "fixingValue": 5.1e-11,
            "DiscountFactor": 5.1e-11, "PresentValue": 1.2e-8, "PresentValue(Base)": 1.2e-8,
            "FXRate(Local-Base)": 5.1e-11}


