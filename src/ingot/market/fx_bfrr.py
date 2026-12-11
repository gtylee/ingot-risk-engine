"""Source-neutral implementation of ORE's BFRR FX volatility surface."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import exp, isfinite, log, sqrt
from typing import Literal

import QuantLib as ql

from ingot.errors import UnsupportedInputError


Delta = Literal["Spot", "Forward", "PaSpot", "PaForward"]
Atm = Literal["AtmForward", "AtmSpot", "AtmDeltaNeutral", "AtmGammaMax", "AtmVegaMax", "AtmPutCall50", "AtmNull"]


@dataclass(frozen=True, slots=True)
class FxBfrrPillar:
    expiry: date
    atm_vol: float
    butterflies: tuple[float, ...]
    risk_reversals: tuple[float, ...]
    delta_type: Delta
    atm_type: Atm
    atm_delta_type: Delta

    def __post_init__(self) -> None:
        if (not self.butterflies or len(self.butterflies) != len(self.risk_reversals)
                or not isfinite(self.atm_vol) or self.atm_vol <= 0
                or any(not isfinite(v) for v in (*self.butterflies, *self.risk_reversals))):
            raise ValueError("invalid BFRR expiry quote row")


_DELTA_TYPES = {
    "Spot": ql.DeltaVolQuote.Spot, "Forward": ql.DeltaVolQuote.Fwd,
    "PaSpot": ql.DeltaVolQuote.PaSpot, "PaForward": ql.DeltaVolQuote.PaFwd,
}
_ATM_TYPES = {
    "AtmForward": ql.DeltaVolQuote.AtmFwd,
    "AtmSpot": ql.DeltaVolQuote.AtmSpot,
    "AtmDeltaNeutral": ql.DeltaVolQuote.AtmDeltaNeutral,
    "AtmGammaMax": ql.DeltaVolQuote.AtmGammaMax,
    "AtmVegaMax": ql.DeltaVolQuote.AtmVegaMax,
    "AtmPutCall50": ql.DeltaVolQuote.AtmPutCall50,
    "AtmNull": ql.DeltaVolQuote.AtmNull,
}


def _simple_delta(strike: float, forward: float, atm_vol: float, time: float) -> float:
    if strike <= 0 or forward <= 0 or atm_vol <= 0 or time <= 0:
        raise ValueError("simple-delta geometry requires positive strike, forward, vol and time")
    return ql.CumulativeNormalDistribution()(log(strike / forward) / (atm_vol * sqrt(time)))


class _Smile:
    def __init__(self, *, spot, dom, foreign, time, deltas, put_vols, call_vols,
                 atm_vol, delta_type, atm_type, interpolation):
        self.spot, self.dom, self.foreign = spot, dom, foreign
        self.time, self.atm_vol = time, atm_vol
        self.forward = spot / dom * foreign
        xs, ys = [], []
        for delta, vol in zip(deltas, put_vols, strict=True):
            calc = ql.BlackDeltaCalculator(ql.Option.Put, _DELTA_TYPES[delta_type], spot, dom, foreign, vol * sqrt(time))
            strike = calc.strikeFromDelta(-delta)
            xs.append(_simple_delta(strike, self.forward, atm_vol, time))
            ys.append(log(vol))
        atm_calc = ql.BlackDeltaCalculator(
            ql.Option.Call, _DELTA_TYPES[atm_type[1]], spot, dom, foreign, atm_vol * sqrt(time))
        atm_strike = atm_calc.atmStrike(_ATM_TYPES[atm_type[0]])
        xs.append(_simple_delta(atm_strike, self.forward, atm_vol, time))
        ys.append(log(atm_vol))
        for delta, vol in reversed(tuple(zip(deltas, call_vols, strict=True))):
            calc = ql.BlackDeltaCalculator(ql.Option.Call, _DELTA_TYPES[delta_type], spot, dom, foreign, vol * sqrt(time))
            strike = calc.strikeFromDelta(delta)
            xs.append(_simple_delta(strike, self.forward, atm_vol, time))
            ys.append(log(vol))
        pairs = sorted(zip(xs, ys))
        self.xs = tuple(x for x, _ in pairs)
        self.ys = tuple(y for _, y in pairs)
        if any(b - a < 1e-12 for a, b in zip(self.xs, self.xs[1:])):
            raise ValueError("BFRR smile interpolation nodes are numerically coincident")
        if interpolation == "Cubic":
            self.interpolation = ql.CubicNaturalSpline(list(self.xs), list(self.ys))
        elif interpolation == "Linear":
            self.interpolation = ql.LinearInterpolation(list(self.xs), list(self.ys))
        else:
            raise UnsupportedInputError(f"unsupported BFRR smile interpolation {interpolation!r}")

    def vol(self, strike):
        x = _simple_delta(strike, self.forward, self.atm_vol, self.time)
        return exp(float(self.interpolation(x, True)))

    def strike_from_delta(self, option_type, delta, delta_type):
        def f(log_strike):
            strike = exp(log_strike)
            vol = self.vol(strike)
            calc = ql.BlackDeltaCalculator(option_type, _DELTA_TYPES[delta_type], self.spot,
                                           self.dom, self.foreign, vol * sqrt(self.time))
            target = delta if option_type == ql.Option.Call else -delta
            return float(calc.deltaFromStrike(strike)) - target
        guess_calc = ql.BlackDeltaCalculator(
            option_type, _DELTA_TYPES[delta_type], self.spot, self.dom, self.foreign,
            self.atm_vol * sqrt(self.time))
        guess = log(float(guess_calc.strikeFromDelta(delta if option_type == ql.Option.Call else -delta)))
        return exp(float(ql.Brent().solve(f, 1e-6, guess, 1e-4)))

    def atm_strike(self, delta_type, atm_type):
        strike = self.forward
        for _ in range(1000):
            calc = ql.BlackDeltaCalculator(ql.Option.Call, _DELTA_TYPES[delta_type], self.spot,
                                           self.dom, self.foreign, self.vol(strike) * sqrt(self.time))
            nxt = float(calc.atmStrike(_ATM_TYPES[atm_type]))
            if abs((nxt - strike) / strike) <= 1e-6:
                return nxt
            strike = nxt
        raise ValueError("BFRR ATM strike did not converge")


def _build_smile(*, spot, dom, foreign, time, deltas, pillar, delta_type, atm_type,
                 interpolation, broker_style, rr_sign, butterfly_tolerance):
    def direct(bfs):
        put, call = [], []
        for bf, rr in zip(bfs, pillar.risk_reversals, strict=True):
            if broker_style:
                pvol = pillar.atm_vol + bf - 0.5 * rr_sign * rr
                cvol = pillar.atm_vol + bf + 0.5 * rr_sign * rr
            else:
                pvol = pillar.atm_vol + bf - 0.5 * rr_sign * rr
                cvol = pillar.atm_vol + bf + 0.5 * rr_sign * rr
            if min(pvol, cvol) <= 0:
                raise ValueError("BFRR quotes imply a non-positive wing volatility")
            put.append(pvol)
            call.append(cvol)
        return _Smile(spot=spot, dom=dom, foreign=foreign, time=time, deltas=deltas,
                      put_vols=put, call_vols=call, atm_vol=pillar.atm_vol,
                      delta_type=delta_type, atm_type=atm_type, interpolation=interpolation)

    if not broker_style:
        return direct(pillar.butterflies), interpolation

    forward = spot / dom * foreign
    market_strikes = []
    market_values = []
    for delta, bf in zip(deltas, pillar.butterflies, strict=True):
        stddev = (pillar.atm_vol + bf) * sqrt(time)
        if stddev <= 0:
            raise ValueError("broker butterfly volatility must be positive")
        put_calc = ql.BlackDeltaCalculator(ql.Option.Put, _DELTA_TYPES[delta_type], spot, dom, foreign, stddev)
        call_calc = ql.BlackDeltaCalculator(ql.Option.Call, _DELTA_TYPES[delta_type], spot, dom, foreign, stddev)
        kp = float(put_calc.strikeFromDelta(-delta))
        kc = float(call_calc.strikeFromDelta(delta))
        market_strikes.append((kp, kc))
        market_values.append(float(ql.blackFormula(ql.Option.Put, kp, forward, stddev)
                                   + ql.blackFormula(ql.Option.Call, kc, forward, stddev)))
    rr_abs = [abs(v) for v in pillar.risk_reversals]
    x = [log(max(0.0001, bf - 0.5 * rr + pillar.atm_vol))
         for bf, rr in zip(pillar.butterflies, rr_abs, strict=True)]

    def residual(values):
        bfs = [exp(v) + 0.5 * rr - pillar.atm_vol for v, rr in zip(values, rr_abs, strict=True)]
        smile = direct(bfs)
        out = []
        for (kp, kc), market_value in zip(market_strikes, market_values, strict=True):
            pv, cv = smile.vol(kp), smile.vol(kc)
            model_value = (ql.blackFormula(ql.Option.Put, kp, forward, pv * sqrt(time))
                           + ql.blackFormula(ql.Option.Call, kc, forward, cv * sqrt(time)))
            out.append((float(model_value) - market_value) / market_value)
        return out

    # Small damped Gauss-Newton fit to ORE's broker butterfly premium objective.
    damping = 1e-3
    rv = residual(x)
    for _ in range(100):
        objective = sqrt(sum(v * v for v in rv)) / len(rv)
        if objective < min(1e-10, butterfly_tolerance * 1e-6):
            break
        columns = []
        for j in range(len(x)):
            step = 1e-5
            xp, xm = list(x), list(x)
            xp[j] += step
            xm[j] -= step
            rp, rm = residual(xp), residual(xm)
            columns.append([(a - b) / (2 * step) for a, b in zip(rp, rm, strict=True)])
        jac = [[columns[j][i] for j in range(len(x))] for i in range(len(rv))]
        normal = [[sum(row[i] * row[j] for row in jac) + (damping if i == j else 0.0)
                   for j in range(len(x))] for i in range(len(x))]
        grad = [sum(row[j] * val for row, val in zip(jac, rv, strict=True)) for j in range(len(x))]
        try:
            delta_x = _solve(normal, [-v for v in grad])
        except ValueError:
            damping *= 10
            continue
        trial_x = [a + b for a, b in zip(x, delta_x, strict=True)]
        trial_r = residual(trial_x)
        if sum(v * v for v in trial_r) < sum(v * v for v in rv):
            x, rv = trial_x, trial_r
            damping = max(1e-12, damping / 3)
        else:
            damping = min(1e12, damping * 10)
    quality = sqrt(sum(v * v for v in rv)) / len(rv)
    if quality >= butterfly_tolerance:
        raise ValueError(f"broker butterfly fit residual {quality:g} exceeds tolerance {butterfly_tolerance:g}")
    fitted_bf = [exp(v) + 0.5 * rr - pillar.atm_vol for v, rr in zip(x, rr_abs, strict=True)]
    return direct(fitted_bf), interpolation


def _solve(matrix, rhs):
    n = len(rhs)
    a = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for i in range(n):
        pivot = max(range(i, n), key=lambda k: abs(a[k][i]))
        if abs(a[pivot][i]) < 1e-18:
            raise ValueError("singular BFRR fit system")
        a[i], a[pivot] = a[pivot], a[i]
        scale = a[i][i]
        a[i] = [v / scale for v in a[i]]
        for k in range(n):
            if k != i:
                factor = a[k][i]
                a[k] = [u - factor * v for u, v in zip(a[k], a[i], strict=True)]
    return [a[i][-1] for i in range(n)]


class FxBfrrSurface:
    """ORE BFRR convention surface over configured expiry and delta quotes."""

    def __init__(self, *, asof: date, pillars: tuple[FxBfrrPillar, ...], deltas: tuple[float, ...],
                 spot: float, domestic_curve, foreign_curve, surface_calendar, day_counter,
                 spot_calendar, spot_days: int, switch_date: date, long_delta_type: Delta,
                 long_atm_type: Atm, risk_reversal_in_favor: str = "Call",
                 butterfly_style: str = "Broker", smile_interpolation: str = "Cubic",
                 time_interpolation: str = "V", time_weighting: str = "",
                 butterfly_error_tolerance: float = 0.01, quote_duplicates=()):
        if not pillars or any(b.expiry <= a.expiry for a, b in zip(pillars, pillars[1:])):
            raise ValueError("BFRR expiry pillars must be nonempty and strictly ascending")
        if any(len(p.butterflies) != len(deltas) for p in pillars):
            raise ValueError("BFRR expiry quote dimensions differ from configured deltas")
        if risk_reversal_in_favor not in {"Call", "Put"}:
            raise UnsupportedInputError("BFRR risk reversal direction must be Call or Put")
        if butterfly_style not in {"Broker", "NonBroker"}:
            raise UnsupportedInputError(f"unsupported BFRR butterfly style {butterfly_style!r}")
        if smile_interpolation not in {"Cubic", "Linear"}:
            raise UnsupportedInputError(f"unsupported BFRR smile interpolation {smile_interpolation!r}")
        if time_interpolation not in {"V", "V2T"}:
            raise UnsupportedInputError(f"unsupported BFRR time interpolation {time_interpolation!r}")
        if time_weighting:
            raise UnsupportedInputError("configured FX volatility time weighting is unsupported")
        if spot_days < 0 or not isfinite(spot) or spot <= 0 or butterfly_error_tolerance <= 0:
            raise ValueError("invalid BFRR spot/settlement/tolerance inputs")
        self.asof, self.pillars, self.deltas = asof, pillars, tuple(deltas)
        self.spot, self.dom_curve, self.for_curve = spot, domestic_curve, foreign_curve
        self.surface_calendar, self.day_counter = surface_calendar, day_counter
        self.spot_calendar, self.spot_days = spot_calendar, spot_days
        self.switch_date, self.long_dt, self.long_at = switch_date, long_delta_type, long_atm_type
        self.rr_sign = 1.0 if risk_reversal_in_favor == "Call" else -1.0
        self.broker = butterfly_style == "Broker"
        self.interpolation, self.time_interpolation = smile_interpolation, time_interpolation
        self.bf_tolerance = butterfly_error_tolerance
        self.quote_duplicates = tuple(quote_duplicates)
        self.spot_settle = self.spot_calendar.advance(ql.Date.from_date(asof), spot_days, ql.Days)
        self.spot_dom_disc = self.dom_curve.discount(self.spot_settle)
        self.spot_for_disc = self.for_curve.discount(self.spot_settle)
        if self.spot_dom_disc <= 0 or self.spot_for_disc <= 0:
            raise ValueError("BFRR settlement discount factors must be positive")
        self._smiles = {}
        self._cache = {}
        self.expiry_dates = tuple(ql.Date.from_date(p.expiry) for p in pillars)
        self.expiry_times = tuple(self.day_counter.yearFraction(ql.Date.from_date(self.asof), d)
                                  for d in self.expiry_dates)

    def _pillar_smile(self, i):
        if i in self._smiles:
            return self._smiles[i]
        p = self.pillars[i]
        qdate = ql.Date.from_date(p.expiry)
        settle = self.spot_calendar.advance(qdate, self.spot_days, ql.Days)
        dom = self.dom_curve.discount(settle) / self.spot_dom_disc
        foreign = self.for_curve.discount(settle) / self.spot_for_disc
        time = self.expiry_times[i]
        short = p.expiry < self.switch_date
        dt = p.delta_type if short else self.long_dt
        at = p.atm_type if short else self.long_at
        atm_delta_type = p.atm_delta_type if short else self.long_dt
        conventions = (at, atm_delta_type)
        try:
            smile, used = _build_smile(
                spot=self.spot, dom=dom, foreign=foreign, time=time, deltas=self.deltas,
                pillar=p, delta_type=dt, atm_type=conventions,
                interpolation=self.interpolation, broker_style=self.broker,
                rr_sign=self.rr_sign, butterfly_tolerance=self.bf_tolerance)
        except Exception:
            if self.interpolation != "Cubic":
                raise
            smile, used = _build_smile(
                spot=self.spot, dom=dom, foreign=foreign, time=time, deltas=self.deltas,
                pillar=p, delta_type=dt, atm_type=conventions,
                interpolation="Linear", broker_style=self.broker,
                rr_sign=self.rr_sign, butterfly_tolerance=self.bf_tolerance)
        self._smiles[i] = (smile, used)
        return self._smiles[i]

    def black_vol(self, expiry: date, strike: float) -> float:
        if not isfinite(strike) or strike <= 0:
            raise ValueError("FX strike must be positive and finite")
        qdate = ql.Date.from_date(expiry)
        t = self.day_counter.yearFraction(ql.Date.from_date(self.asof), qdate)
        t = max(t, 1.0 / 365.0)
        t = min(t, self.expiry_times[-1])
        key = t
        if key in self._cache:
            return self._cache[key].vol(strike)
        ip = next((i for i, ti in enumerate(self.expiry_times) if ti > t), None)
        im = next((i for i in reversed(range(len(self.expiry_times))) if self.expiry_times[i] <= t), None)
        if im is None:
            im = ip
        if ip is None:
            ip = im
        sm, interp_m = self._pillar_smile(im)
        sp, interp_p = self._pillar_smile(ip)
        dtc = "Forward" if self.pillars[0].delta_type in {"Spot", "Forward"} else "PaForward"
        atc = "AtmDeltaNeutral"
        atm_m = sm.vol(sm.atm_strike(dtc, atc))
        atm_p = sp.vol(sp.atm_strike(dtc, atc))
        put_m = [sm.vol(sm.strike_from_delta(ql.Option.Put, d, dtc)) for d in self.deltas]
        call_m = [sm.vol(sm.strike_from_delta(ql.Option.Call, d, dtc)) for d in self.deltas]
        put_p = [sp.vol(sp.strike_from_delta(ql.Option.Put, d, dtc)) for d in self.deltas]
        call_p = [sp.vol(sp.strike_from_delta(ql.Option.Call, d, dtc)) for d in self.deltas]
        if ip == im:
            atm, puts, calls = atm_m, put_m, call_m
        else:
            a = (t - self.expiry_times[im]) / (self.expiry_times[ip] - self.expiry_times[im])
            if self.time_interpolation == "V":
                blend = lambda x, y: (1 - a) * x + a * y
            else:
                blend = lambda x, y: sqrt(((1 - a) * x * x * self.expiry_times[im]
                                           + a * y * y * self.expiry_times[ip]) / t)
            atm = blend(atm_m, atm_p)
            puts = [blend(x, y) for x, y in zip(put_m, put_p, strict=True)]
            calls = [blend(x, y) for x, y in zip(call_m, call_p, strict=True)]
        settle = self.spot_calendar.advance(qdate, self.spot_days, ql.Days)
        dom = self.dom_curve.discount(settle) / self.spot_dom_disc
        foreign = self.for_curve.discount(settle) / self.spot_for_disc
        try:
            final = _Smile(spot=self.spot, dom=dom, foreign=foreign, time=t,
                           deltas=self.deltas, put_vols=puts, call_vols=calls,
                           atm_vol=atm, delta_type=dtc, atm_type=(atc, dtc),
                           interpolation="Linear" if "Linear" in {interp_m, interp_p} else "Cubic")
        except Exception:
            final = _Smile(spot=self.spot, dom=dom, foreign=foreign, time=t,
                           deltas=self.deltas, put_vols=puts, call_vols=calls,
                           atm_vol=atm, delta_type=dtc, atm_type=(atc, dtc), interpolation="Linear")
        self._cache[key] = final
        return final.vol(strike)

    def blackVol(self, expiry, strike, extrapolate=True):
        date_value = expiry.to_date() if isinstance(expiry, ql.Date) else expiry
        return self.black_vol(date_value, strike)


__all__ = ["FxBfrrPillar", "FxBfrrSurface"]
