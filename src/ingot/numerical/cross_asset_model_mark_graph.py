"""Shared native mark kernels on differentiable LGM/FX model paths.

The source's exact curve role/date geometry is immutable. Only model loading,
variance, state and FX paths carry derivatives. Pricing curves, observed
fixings, trade terms and credit inputs stay fixed.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ingot.cashflows.amounts import simple_forward_from_discounts
from ingot.scenario_pricing.lgm_conditional_bonds import _discount_at
from ingot.simulation.lgm import lgm_conditional_bond_value,lgm_numeraire_value
from ingot.numerical.cross_asset_path_aad import model_curve_metadata


@dataclass(frozen=True,slots=True)
class ModelBondGeometry:
    """One source-bound rate factor, discount role, and model-time pair."""
    reference: str
    currency: str
    valuation: date
    maturity: date
    row: int
    time: float
    maturity_time: float
    discount: float
    maturity_discount: float


class ModelBondGeometryCollector:
    """Resolve only the bond coordinates actually requested by shared pricers."""
    def __init__(self,source):
        self.source=source
        self.geometry={}

    def bond(self,binding,valuation,maturity):
        key=(binding.reference,valuation,maturity)
        if key not in self.geometry:
            row,time,maturity_time=self.source._coordinates(binding.currency,valuation,maturity)
            discounts=(_discount_at(binding.curve,valuation,time),
                _discount_at(binding.curve,maturity,maturity_time))
            self.geometry[key]=ModelBondGeometry(binding.reference,binding.currency,valuation,maturity,
                row,time,maturity_time,*discounts)
        return 0.

    def forward_rate(self,index,valuation,value_date,maturity,accrual):
        binding=self.source.projection_curves[index]
        self.bond(binding,valuation,value_date)
        self.bond(binding,valuation,maturity)
        return 0.

    def cashflow_mark(self,currency,amount,valuation,payment):
        self.bond(self.source.discount_curves[currency],valuation,payment)
        return 0.


def pricing_role_receipt(source):
    """Exact selected pricing roles and immutable curve metadata."""
    return tuple((role,key,binding.currency,binding.reference,model_curve_metadata(binding.curve))
                 for role,bindings in (("discount",source.discount_curves),("projection",source.projection_curves))
                 for key,binding in bindings.items())


def verify_bond_geometry(source,geometry):
    """Reject changed source curves, even if an underlying callable is mutable."""
    roles={binding.reference:binding for binding in (
        *source.discount_curves.values(),*source.projection_curves.values())}
    for point in geometry:
        binding=roles.get(point.reference)
        if binding is None or binding.currency!=point.currency:
            raise ValueError("bound model-risk curve role changed after preparation")
        row,time,maturity=source._coordinates(point.currency,point.valuation,point.maturity)
        if (row,time,maturity)!= (point.row,point.time,point.maturity_time) or (
                _discount_at(binding.curve,point.valuation,time),
                _discount_at(binding.curve,point.maturity,maturity)) != (point.discount,point.maturity_discount):
            raise ValueError("bound model-risk bond curve receipt changed after preparation")


class DynamicModelGraphMarket:
    """Backend-preserving conditional market used by native shared mark kernels."""
    def __init__(self,plan,parameters,path_values,ops):
        self.plan=plan
        self.parameters=parameters
        self.path_values=path_values
        self.ops=ops
        self.graph=plan.model_paths.graph
        self.currencies=self.graph.spec.currencies
        self.source=plan.source
        self._points={(point.reference,point.valuation,point.maturity):point for point in plan.bond_geometry}
        self._bond_cache={}
        self._loading_cache={}
        self._zeta_cache={}
        self._spots={}

    def _loading(self,index,time):
        key=(index,time)
        if key not in self._loading_cache:
            self._loading_cache[key]=self.graph.loading(index,time,self.parameters)
        return self._loading_cache[key]

    def _zeta(self,index,time):
        key=(index,time)
        if key not in self._zeta_cache:
            self._zeta_cache[key]=self.graph.zeta(index,time,self.parameters)
        return self._zeta_cache[key]

    def bond(self,binding,valuation,maturity):
        key=(binding.reference,valuation,maturity)
        if key not in self._bond_cache:
            point=self._points[key]
            index=self.currencies.index(point.currency)
            if point.time==point.maturity_time:
                result=self.parameters.sum().mul(0).add(1.).expand(self.path_values.shape[-1])
            else:
                result=lgm_conditional_bond_value(point.discount,point.maturity_discount,
                    self._loading(index,point.time),self._loading(index,point.maturity_time),
                    self._zeta(index,point.time),self.path_values[point.row,index],exp_fn=self.ops.exp)
            self.ops.validate_positive(result)
            self._bond_cache[key]=result
        return self._bond_cache[key]

    def forward_rate(self,index,valuation,value_date,maturity,accrual):
        binding=self.source.projection_curves[index]
        return simple_forward_from_discounts(self.bond(binding,valuation,value_date),
            self.bond(binding,valuation,maturity),accrual)

    def cashflow_mark(self,currency,amount,valuation,payment):
        result=amount*self.bond(self.source.discount_curves[currency],valuation,payment)
        if currency!=self.graph.spec.domestic_currency:
            row=self.plan.dates.index(valuation)
            key=currency,row
            if key not in self._spots:
                fx_index=self.currencies.index(currency)-1
                self._spots[key]=self.ops.exp(self.path_values[row,len(self.currencies)+fx_index])
            result=result*self._spots[key]
        self.ops.validate(result)
        return result

    def numeraires(self):
        rows=[]
        for row,time in enumerate(self.plan.model_paths.grid.model_times):
            result=lgm_numeraire_value(self.plan.domestic_discounts[row],self._loading(0,time),
                self._zeta(0,time),self.path_values[row,0],exp_fn=self.ops.exp)
            self.ops.validate_positive(result)
            rows.append(result)
        return self.ops.stack(rows).T
