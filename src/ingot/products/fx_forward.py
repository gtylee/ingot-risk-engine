"""Shared deliverable two-leg FX arithmetic on evaluated market inputs."""


def deliverable_fx_forward_value(bought_amount, bought_discount, bought_fx_to_base,
                                 sold_amount, sold_discount, sold_fx_to_base):
    """Local discounted cash amounts converted once into the reporting currency.

    Scalars and graph-bearing arrays use the same arithmetic; the caller
    validates the factors and resolves their source quote orientation.
    """
    return (bought_amount * bought_discount * bought_fx_to_base
            - sold_amount * sold_discount * sold_fx_to_base)
