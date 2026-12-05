"""Pinned MinimalSetup EURGBP ATM vol and GBPEUR FX calibration targets.

OREData fxvolcurve.cpp uses BlackConstantVol for a single selected ATM quote.
FxBsBuilder calibrates GBP/EUR (foreign GBP, domestic EUR), at unadjusted
today+tenor expiries with ATMF strikes. This builds observable Black targets;
it does not fit CrossCcyLGM sigma or price that model.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from math import erf, exp, isfinite, log, sqrt
from pathlib import Path
import xml.etree.ElementTree as ET

import QuantLib as ql

from ingot.adapters.ore_input import UnsupportedInputError
from ingot.market.minimal_setup import build_minimal_setup_eur_closure
from ingot.market.minimal_setup_gbp_fx import build_minimal_setup_gbp_fx_closure


@dataclass(frozen=True, slots=True)
class MinimalFxTarget:
    tenor: str
    expiry: date
    gbpeur_spot: float
    date_forward: float
    helper_forward: float
    strike_atmf: float
    quoted_vol: float
    eur_time: float
    target_eur_per_gbp: float
    independent_eur_per_gbp: float
    residual_eur_per_gbp: float


@dataclass(frozen=True, slots=True)
class MinimalFxVolClosure:
    asof: date
    source_pair: str
    calibration_pair: str
    source_quote_id: str
    source_quote_vol: float
    source_expiry: date
    source_quote_residual: float
    targets: tuple[MinimalFxTarget, ...]
    source_hashes: tuple[tuple[str, str], ...]
    volatility: ql.BlackConstantVol
    scope: str = 'observed_ATM_Black_targets_no_CrossCcyLGM_fit'


_SIMULATION_SHA = 'da10df8fa5f86244f66a327039f04db61d67e9bea7a9281869a9e48cff13e03c'
_PRICING_SHA = 'f9b9a6e13cd853c38dc2badf83af764134eee8ed8c791ca4daa3c5e77c5a64ba'
_TENORS = ('1Y','2Y','3Y','4Y','5Y','10Y')
_QUOTE = 'FX_OPTION/RATE_LNVOL/EUR/GBP/1Y/ATM'


def _one(root: ET.Element, path: str, label: str) -> ET.Element:
    found = root.findall(path)
    if len(found) != 1:
        raise UnsupportedInputError(f'exactly one {label} required')
    return found[0]


def _text(root: ET.Element, path: str, expected: str, label: str) -> None:
    if (_one(root,path,label).text or '').strip() != expected:
        raise UnsupportedInputError(f'{label} differs from pinned MinimalSetup')


def _normal(x: float) -> float:
    return .5*(1.0+erf(x/sqrt(2.0)))


def build_minimal_setup_eurgbp_fx_vol(source_input: Path,
                                      gbp_pin_input: Path) -> MinimalFxVolClosure:
    source = Path(source_input)
    # The Engine ore.xml selects libor; the integrated GBP closure pins the
    # PythonORE ore.xml selecting default. All economic input files are byte
    # identical and libor resolves to the same default market configuration.
    eur = build_minimal_setup_eur_closure(source)
    gbp_source = Path(gbp_pin_input)
    gbp = build_minimal_setup_gbp_fx_closure(gbp_source)
    common = ('todaysmarket.xml','curveconfig.xml','conventions.xml',
              'market_20160205_flat.txt')
    if (eur.snapshot.asof != gbp.asof or
            any((source/name).read_bytes() != (gbp_source/name).read_bytes()
                for name in common)):
        raise UnsupportedInputError('EUR and GBP source closure identities differ')
    if dict(gbp.named_roles).get('fx:EURGBP') != 'FX/EUR/GBP':
        raise UnsupportedInputError('EURGBP spot role differs from source')
    if gbp.gbp_per_eur <= 0:
        raise UnsupportedInputError('EURGBP spot must be positive')
    extra = []
    for name, expected in (('simulation.xml',_SIMULATION_SHA),
                           ('pricingengine.xml',_PRICING_SHA)):
        path = source/name
        if path.is_symlink() or not path.is_file():
            raise UnsupportedInputError(f'{name} must be a regular source file')
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        if digest != expected:
            raise UnsupportedInputError(f'{name} differs from pinned MinimalSetup')
        extra.append((name,digest))
    ore = ET.parse(source/'ore.xml').getroot()
    _text(ore,"./Markets/Parameter[@name='fxcalibration']",'libor','FX calibration selector')
    _text(ore,"./Setup/Parameter[@name='pricingEnginesFile']",'pricingengine.xml','pricing engines path')
    _text(ore,"./Analytics/Analytic[@type='simulation']/Parameter[@name='simulationConfigFile']",
          'simulation.xml','simulation config path')
    config = ET.parse(source/'curveconfig.xml').getroot()
    node = _one(config,"./FXVolatilities/FXVolatility[CurveId='EURGBP']",'EURGBP FX vol config')
    expected_tags = {'CurveId','CurveDescription','Dimension','Expiries','FXSpotID'}
    tags = [child.tag for child in node]
    if len(tags) != len(expected_tags) or set(tags) != expected_tags:
        raise UnsupportedInputError('unsupported or duplicate EURGBP FX volatility field')
    for path, value, label in (('./Dimension','ATM','FX vol dimension'),
                               ('./Expiries','1Y','FX vol expiry'),
                               ('./FXSpotID','FX/EUR/GBP','FX vol spot role')):
        _text(node,path,value,label)
    today = ET.parse(source/'todaysmarket.xml').getroot()
    _text(today,"./FxVolatilities[@id='default']/FxVolatility[@pair='EURGBP']",
          'FXVolatility/EUR/GBP/EURGBP','EURGBP vol mapping')
    lines = (source/'market_20160205_flat.txt').read_text().splitlines()
    selected = []
    for line in lines:
        fields = line.partition('#')[0].split()
        if len(fields) == 3 and fields[1] == _QUOTE:
            if fields[0] != '20160205':
                raise UnsupportedInputError('EURGBP FX vol quote has wrong date')
            try:
                selected.append(float(fields[2]))
            except ValueError as exc:
                raise UnsupportedInputError('invalid EURGBP FX vol quote') from exc
    if len(selected) != 1 or not isfinite(selected[0]) or selected[0] <= 0:
        raise UnsupportedInputError('one positive EURGBP ATM quote required')
    quoted_vol = selected[0]
    asof = ql.Date(5,2,2016)
    asof_py = date(2016,2,5)
    # ORE FX config's absent Calendar defaults to EUR,GBP; absent day count
    # defaults to A365. One ATM quote chooses BlackConstantVol (all dates).
    calendar = ql.JointCalendar(ql.TARGET(),ql.UnitedKingdom(ql.UnitedKingdom.Exchange))
    source_expiry = calendar.advance(asof,ql.Period('1Y'))
    vol = ql.BlackConstantVol(asof,calendar,quoted_vol,ql.Actual365Fixed())
    source_residual = float(vol.blackVol(source_expiry,0.0))-quoted_vol
    if abs(source_residual) > 1e-15:
        raise UnsupportedInputError('EURGBP source ATM quote fails reprice')
    sim = ET.parse(source/'simulation.xml').getroot()
    fx_node = _one(sim,".//ForeignExchangeModels/CrossCcyLGM[@foreignCcy='GBP']",
                   'GBP FX calibration model')
    if len(sim.findall(".//ForeignExchangeModels/CrossCcyLGM[@foreignCcy='GBP']")) != 1:
        raise UnsupportedInputError('duplicate GBP FX calibration model')
    for path, value, label in (('./DomesticCcy','EUR','FX domestic currency'),
                               ('./CalibrationType','Bootstrap','FX calibration type'),
                               ('./Sigma/Calibrate','Y','FX sigma calibration flag'),
                               ('./Sigma/ParamType','Piecewise','FX sigma parameter type')):
        _text(fx_node,path,value,label)
    tenors = tuple(x.strip() for x in _one(fx_node,'./CalibrationOptions/Expiries',
                                           'FX option target expiries').text.split(','))
    if tenors != _TENORS or (_one(fx_node,'./CalibrationOptions/Strikes',
                                'FX option target strikes').text or '').strip():
        raise UnsupportedInputError('unsupported FX calibration option targets')
    # Empty Strikes expands to ATMF in FxBsData::fromXML. The source Sigma
    # grid/initial values are model parameters, not observed target quotes.
    _text(fx_node,'./Sigma/TimeGrid','1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0',
          'FX sigma grid')
    sigma = tuple(float(x.strip()) for x in _one(fx_node,'./Sigma/InitialValue',
                                                'FX initial sigmas').text.split(','))
    if sigma != (.1,)*8:
        raise UnsupportedInputError('FX initial sigmas differ from source')
    engine = ET.parse(source/'pricingengine.xml').getroot()
    fx_engine = _one(engine,"./Product[@type='FxOption']",'FX option pricing engine')
    _text(fx_engine,'./Model','GarmanKohlhagen','FX option model')
    _text(fx_engine,'./Engine','AnalyticEuropeanEngine','FX option engine')
    eur_curve = eur.market.discount_curves['EUR']
    gbp_curve = gbp.gbp1d
    if eur_curve.referenceDate() != asof or gbp_curve.referenceDate() != asof:
        raise UnsupportedInputError('EUR/GBP curve clocks differ from FX vol asof')
    spot_inverse = 1.0/gbp.gbp_per_eur  # EUR per GBP for ORE's GBPEUR model.
    targets = []
    for tenor in tenors:
        # FxBsBuilder::optionExpiry uses today + Period, without calendar
        # adjustment. The raw 1Y quote expiry above is calendar advanced.
        exercise = asof + ql.Period(tenor)
        tau_eur = eur_curve.timeFromReference(exercise)
        d_eur_date = float(eur_curve.discount(exercise))
        d_gbp_date = float(gbp_curve.discount(exercise))
        strike = spot_inverse*d_gbp_date/d_eur_date
        # FxEqOptionHelper::performCalculations uses the domestic curve time
        # for both curve discount(Time) overloads, even when GBP has A365F.
        d_eur_time = float(eur_curve.discount(tau_eur))
        d_gbp_time = float(gbp_curve.discount(tau_eur))
        helper_forward = spot_inverse*d_gbp_time/d_eur_time
        option_type = ql.Option.Call if strike >= helper_forward else ql.Option.Put
        stddev = quoted_vol*sqrt(tau_eur)
        ql_price = float(ql.blackFormula(option_type,strike,helper_forward,stddev,d_eur_time))
        d1 = (log(helper_forward/strike)+.5*stddev*stddev)/stddev
        d2 = d1-stddev
        if option_type == ql.Option.Call:
            independent = d_eur_time*(helper_forward*_normal(d1)-strike*_normal(d2))
        else:
            independent = d_eur_time*(strike*_normal(-d2)-helper_forward*_normal(-d1))
        if not isfinite(ql_price) or abs(ql_price-independent) > 1e-12:
            raise UnsupportedInputError(f'FX Black target {tenor} fails independent BSM check')
        targets.append(MinimalFxTarget(tenor,date(exercise.year(),exercise.month(),exercise.dayOfMonth()),
            spot_inverse,strike,helper_forward,strike,quoted_vol,tau_eur,
            ql_price,independent,ql_price-independent))
    return MinimalFxVolClosure(asof_py,'EURGBP','GBPEUR',_QUOTE,quoted_vol,
        date(source_expiry.year(),source_expiry.month(),source_expiry.dayOfMonth()),
        source_residual,tuple(targets),eur.source_hashes+
        (('gbp_pin_ore.xml',dict(gbp.source_hashes)['ore.xml']),)+tuple(extra),vol)
