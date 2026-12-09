"""Physical parallel source-zero shifts on frozen ORE LGM/IR CRN states."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np

from ingot.scenario_pricing.lgm_market import LgmScenarioMarket
from ingot.scenario_pricing.ore_torch_market import OreTorchScenarioMarket
from ingot.scenario_pricing.ore_frozen_shift_geometry import OreFrozenShiftGeometry


@dataclass(frozen=True, slots=True)
class OreFrozenShiftPlan:
    """Explicit physical continuous-zero shifts and modeled oriented FX spots.

    One zero-shift factor per exact source reference used by model discount
    or index-projection recipes; aliased roles share that factor. FX factors
    are positive domestic-per-foreign spot *levels*, not raw FX quote labels.
    Rate-model parameters, volatilities, correlations and IR CRN states are
    frozen. This is not raw-market quote risk or recalibration AAD.
    """

    source_market: LgmScenarioMarket
    model_references: tuple[tuple[str, str], ...] = field(init=False)
    projection_references: tuple[tuple[str, str], ...] = field(init=False)
    curve_references: tuple[str, ...] = field(init=False)
    spot_pairs: tuple[str, ...] = field(init=False)
    factor_ids: tuple[tuple[str, str], ...] = field(init=False)
    base_values: tuple[float, ...] = field(init=False)
    geometry: OreFrozenShiftGeometry = field(init=False, repr=False)
    identity: str = field(init=False)

    def __post_init__(self):
        market = self.source_market
        if not isinstance(market, LgmScenarioMarket) or market.conditional_curve_grid is None:
            raise ValueError("frozen source shifts require an exact ORE moving-tenor market")
        provenance = {}
        def bind(curve, reference=None):
            actual = getattr(curve, "source_reference", None)
            if (not actual or (reference is not None and reference != actual)
                    or not getattr(curve, "provenance", None)
                    or getattr(curve, "term_structure", None) is None):
                raise ValueError("physical shift requires an explicit selected source curve reference")
            previous = provenance.setdefault(actual, curve.provenance)
            if previous != curve.provenance:
                raise ValueError("shared physical curve reference has inconsistent provenance")
            return actual

        model = tuple((ccy, bind(curve)) for ccy, curve in market.spec.rate_curves)
        projections = tuple((name, bind(binding.curve, binding.reference))
                            for name,binding in market.projection_curves.items())
        refs = tuple(dict.fromkeys(ref for _,ref in (*model,*projections)))
        pairs, spots = [], []
        for factor in market.spec.fx_factors:
            if (factor.quote_currency != market.measure_currency
                    or factor.base_currency not in dict(model)):
                raise ValueError("source shift requires modeled foreign/domestic spot orientation")
            values = market.paths.fx_spots[factor.pair][0]
            if (not np.isfinite(values).all() or np.any(values <= 0)
                    or not np.all(values == values[0])):
                raise ValueError("source initial oriented spot must be positive and path independent")
            pairs.append(factor.pair); spots.append(float(values[0]))
        factor_ids = tuple(("continuous_zero_shift", ref) for ref in refs) + tuple(
            ("modeled_fx_spot", pair) for pair in pairs)
        bases = (0.,)*len(refs)+tuple(spots)
        geometry = OreFrozenShiftGeometry.from_market(market)
        payload = (market.paths.identity, market.paths.model_spec_fingerprint,
                   market.paths.array_fingerprint, geometry.identity, model,
                   projections, tuple(sorted(provenance.items())), factor_ids, bases)
        for name,value in (("model_references",model),("projection_references",projections),
                ("curve_references",refs),("spot_pairs",tuple(pairs)),("factor_ids",factor_ids),
                ("base_values",bases),("geometry",geometry),
                ("identity",sha256(repr(payload).encode()).hexdigest())):
            object.__setattr__(self,name,value)


class OreTorchFrozenShiftMarket(OreTorchScenarioMarket):
    """Graph-bearing source market for one factor vector and contiguous paths.

    Apply physical shifts to native source-tenor ratios *before* the native
    floor and interpolation. Preserve exact source model clocks and the
    original IR CRNs, adjusting only the deterministic FX carry and LGM
    numeraire due to the shifted model discount curves.
    """

    def __init__(self, plan: OreFrozenShiftPlan, factors, *,
                 path_start: int = 0, path_stop: int | None = None):
        if not isinstance(plan, OreFrozenShiftPlan):
            raise TypeError("typed frozen source shift plan required")
        super().__init__(plan.source_market,path_start=path_start,path_stop=path_stop)
        self.backend.validate(factors)
        if factors.shape != (len(plan.factor_ids),):
            raise ValueError("frozen source factor vector differs from physical factor axes")
        self.backend.validate_positive(factors[len(plan.curve_references):])
        self.plan, self.factors = plan, factors
        self._curve_index = {ref:i for i,ref in enumerate(plan.curve_references)}
        self._model_index = {ccy:self._curve_index[ref] for ccy,ref in plan.model_references}
        self._spot_index = {pair:i+len(plan.curve_references) for i,pair in enumerate(plan.spot_pairs)}
        self._tenor_spans = {}

    def _node_recipe(self, binding, row, valuation, time, projection):
        return self.plan.geometry.role(binding, projection).recipes[row]

    def _interpolation_geometry(self, binding):
        projection = any(binding is role for role in self.source_market.projection_curves.values())
        geometry = self.plan.geometry.role(binding, projection)
        key = projection, binding.currency, binding.reference
        if key not in self._geometry:
            # Local metadata view only; snapshot remains immutable.
            self._geometry[key] = geometry, geometry.allow_extrapolation
        return self._geometry[key]

    def _source_ratio(self,binding,row,valuation,time,projection,ratio):
        key = row, projection
        spans = self._tenor_spans.get(key)
        if spans is None:
            spans = self.backend.array(self.plan.geometry.spans[key])
            self._tenor_spans[key] = spans
        if spans.shape != ratio.shape:
            raise ValueError("physical tenor shift geometry differs from native moving nodes")
        index = (self._curve_index[binding.reference] if projection
                 else self._model_index[binding.currency])
        return ratio*self.torch.exp(-self.factors[index]*spans)

    def _modeled_spot(self,factor,valuation_date,row):
        base = super()._modeled_spot(factor,valuation_date,row)
        time = self.paths.grid.model_times[row]
        # Native FX daily carry telescopes from P_foreign/P_domestic;
        # this is *exact* deterministic shift with the rate CRNs frozen.
        foreign = self.factors[self._model_index[factor.base_currency]]
        domestic = self.factors[self._model_index[self.measure_currency]]
        index = self._spot_index[factor.pair]
        return (base*self.torch.exp((domestic-foreign)*time)
                *(self.factors[index]/self.plan.base_values[index]))

    def numeraires(self,date_start:int=0,date_stop:int|None=None):
        """Graph [path,date] domestic LGM numeraire, shifted only once."""
        stop = len(self.paths.grid.calendar_dates) if date_stop is None else date_stop
        if (type(date_start) is not int or type(stop) is not int
                or not 0<=date_start<stop<=len(self.paths.grid.calendar_dates)):
            raise ValueError("frozen source numeraires require exact contiguous date coordinates")
        base = self._tensor(self.paths.numeraires[self.measure_currency][
            date_start:stop,self.path_start:self.path_stop])
        times = self.backend.array(self.paths.grid.model_times[date_start:stop])
        shift = self.factors[self._model_index[self.measure_currency]]
        values = base*self.torch.exp(shift*times[:,None])
        self.backend.validate_positive(values)
        return values.T
