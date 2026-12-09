"""Shared deterministic scope checks for securities financing products."""
from ingot.domain.validation import _positive
from ingot.products.bond_terms import BondContract


def require_financed_bond(bond: BondContract) -> None:
    """Fail closed: embedded options, credit and ex-coupon delivery are distinct."""
    if type(bond) is not BondContract:
        raise TypeError("financing requires a plain BondContract")
    _positive(bond.holdings, "underlying bond quantity")
    if bond.credit_curve_id is not None:
        raise ValueError("credit/default-contingent bond financing is unsupported")
    if bond.ex_coupon_terms is not None:
        raise ValueError("ex-coupon bond financing is unsupported; entitlement convention required")
    if bond.income_curve_id is None:
        raise ValueError("bond financing requires an explicit income curve ID")
