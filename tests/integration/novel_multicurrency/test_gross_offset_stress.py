"""Proof that a mixed, multi-agreement stress book is native-valid.

The entire portfolio is deliberately beyond currently composed INGOT ordinary
adapters. A native run is independent evidence, not an INGOT pass. Subsequent
validation can use the exact generated source, never reference outputs at runtime.
"""
from collections import Counter, defaultdict
import csv
import os

import pytest

from .cases import original_sources, _execute, _raw_hashes, _rows
from .gross_offset_cases import NETS, stage_stress

pytestmark = pytest.mark.skipif(os.environ.get('INGOT_NATIVE_ORACLE') != '1',
                               reason='mixed portfolio stress needs independent native ORE')


def test_native_128_trade_mixed_active_csa_contract(original_sources, tmp_path):
    case, trades = stage_stress(original_sources,tmp_path/'native')
    before = _raw_hashes(case)
    result = _execute(case,native=True)
    assert result.returncode == 0, result.stdout+result.stderr
    # Native exit 0 may still omit reports if an analytic silently failed.
    assert before == _raw_hashes(case)
    npvs = _rows(case,'npv.csv',('#TradeId',))
    assert set(npvs) == {(t.get('id'),) for t in trades}
    assert Counter(row['TradeType'] for row in npvs.values()) == {
        'Swap':84,'CapFloor':16,'FxForward':20,'Swaption':4,'CallableSwap':4}
    xva = _rows(case,'xva.csv',('#TradeId','NettingSetId'))
    assert set(xva) == {(t.get('id'),t.findtext('Envelope/NettingSetId')) for t in trades} | {
        ('',ns) for _,ns,_,_ in NETS}
    # Exact opposing local swaps. Two pairs reside across independent legal
    # netting sets for the same counterparty and must never be collapsed.
    for i in (5,6):
        a,b = (npvs[(f'IRS-{i:02}-{k}',)] for k in (0,1))
        assert a['CounterParty'] == b['CounterParty'] and a['NettingSet'] != b['NettingSet']
    pair_marks = defaultdict(dict)
    count=0
    with (case/'Output/rawcube.csv').open() as f:
        for row in csv.DictReader(f):
            count += 1
            if row['#Id'].startswith('IRS-'):
                prefix,side=row['#Id'].rsplit('-',1)
                if int(prefix.rsplit('-',1)[1])<10:
                    key=(row['DateIndex'], row['Sample'])
                    values=pair_marks[prefix].setdefault(key,[None,None])
                    assert values[int(side)] is None
                    values[int(side)]=float(row['Value'])
    assert count == 128*(81*128+1)
    assert len(pair_marks) == 10
    assert all(len(v)==81*128+1 and all(a is not None and b is not None and a+b==0. for a,b in v.values())
               for v in pair_marks.values())
    assert sum(1 for _ in (case/'Output/netcube.csv').open())-1 == 5*(81*128+1)
    for i,(_,net,_,_) in enumerate(NETS):
        profile = _rows(case,f'exposure_nettingset_{net}.csv',('Date',))
        assert len(profile) == 82
        # t0 ExpectedCollateral has legacy report meaning, not a settlement.
        future=[float(row['ExpectedCollateral']) for row in profile.values()
                if row['Date']!='2016-02-05']
        assert bool(max(map(abs,future))) == (i<4)
