"""Synthetic two-notional AUD/NZD exact-event reset contract fixture."""
from datetime import date
from hashlib import sha256

import QuantLib as ql

from ingot.native_ccs_scenarios import NativeCcsComposition
from ingot.products.ccs import CCSContract, CCSContractBook, CCSCoupon, CCSPrincipalEvent, ResetNotional

def _ccs(req, *, start=date(2024,6,3), mid=date(2024,7,3), end=date(2024,8,5), counterparty="cp", netting_set="net"):
    # A foreign/foreign resettable CCS with explicit zero-lag FX rate; two
    # different notionals share the same named quote/fixing, not reset amount.
    a,b="AUD","NZD"
    contracts=[]
    keys={}
    for number,foreign_amount in enumerate((700000.,1100000.)):
        trade_id=f"reset-{number}"
        coupons=[]; principal=[]
        for i,(s,e) in enumerate(((start,mid),(mid,end)),1):
            idx=req.market.index_conventions.make("AUD-BBSW-3M")
            fixing=idx.fixingDate(ql.Date.from_date(s)).to_date()
            reset=ResetNotional(a,foreign_amount,"FX-TEST-AUD-NZD","FX-TEST-AUD-NZD",s,b,a,b)
            keys[(reset.source_fx_index,s)]=s
            accrual=(e-s).days/365
            coupons.extend((CCSCoupon(trade_id,1,i,s,e,e,accrual,a,True,None,"AUD-BBSW-3M",.001,
                        fixing,foreign_amount,None,None),
                            CCSCoupon(trade_id,2,i,s,e,e,accrual,b,False,.032,None,0.,None,
                        None,reset,None)))
            principal.extend((CCSPrincipalEvent(trade_id,2,f"{trade_id}:{i}:start","start",s,b,False,-1,None,reset),
                              CCSPrincipalEvent(trade_id,2,f"{trade_id}:{i}:end","end",e,b,False,1,None,reset)))
        principal.extend((CCSPrincipalEvent(trade_id,1,f"{trade_id}:a-start","start",start,a,True,-1,foreign_amount,None),
                          CCSPrincipalEvent(trade_id,1,f"{trade_id}:a-end","end",end,a,True,1,foreign_amount,None)))
        contracts.append(CCSContract(trade_id,counterparty,netting_set,tuple(coupons),tuple(principal),(a,b)))
    book=CCSContractBook(tuple(contracts),sha256(repr(contracts).encode()).hexdigest(),"b"*64)
    return NativeCcsComposition(req,book,keys,{})

