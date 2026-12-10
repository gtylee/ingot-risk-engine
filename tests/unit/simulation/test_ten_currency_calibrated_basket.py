"""Calibrated source curves and genuine product mix on one native scenario."""
import numpy as np

from ingot.native_ccs_scenarios import run_native_ccs_composition
from ingot.domain.trades import FXForward, Swap
from examples.native_ten_currency_calibrated_book import calibrated_book


def test_actual_curve_source_and_all_four_products_on_one_exact_event_grid():
    comp=calibrated_book(paths=8)
    req=comp.request
    assert len(req.market.curves)==20
    assert all(c.provenance.startswith("source-calibrated:") for c in req.market.curves)
    assert all(s.provenance.startswith("source-calibrated:") for s in req.spots)
    assert len(req.model.currencies)==10
    trades=req.portfolio.trades
    assert sum(isinstance(t,Swap) for t in trades)==30
    assert sum(isinstance(t,FXForward) for t in trades)==9
    assert sum(t.trade_id.startswith("OIS-") for t in trades)==10
    assert len(comp.book.contracts)==2
    paths,exposure,xva=run_native_ccs_composition(comp)
    raw=exposure.raw_cube.marks.array
    assert raw.shape==(41,8,len(paths.grid.calendar_dates))
    assert np.isfinite(raw).all()
    assert set(xva.by_netting_set)=={t.netting_set for t in trades}
    assert xva.cva>=0 and xva.dva>=0
    np.testing.assert_allclose(raw[:,:,0],np.repeat(raw[:,:1,0],8,axis=1),rtol=0,atol=1e-8)
    np.testing.assert_array_equal(raw[:,:,-1],0.)
