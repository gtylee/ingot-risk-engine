"""Bind selected rates curve identities to the configured ORE roles."""

from ingot.errors import UnsupportedInputError


def _yield_reference(value: str, label: str, currency: str | None = None) -> str:
    pieces = value.split("/") if isinstance(value, str) else ()
    if (len(pieces) != 3 or pieces[0] != "Yield" or not pieces[1]
            or not pieces[2] or any(piece != piece.strip() for piece in pieces)):
        raise UnsupportedInputError(f"{label} must resolve to Yield/CURRENCY/CurveId")
    result_currency = pieces[1].upper()
    if currency is not None and result_currency != currency.upper():
        raise UnsupportedInputError(f"{label} currency differs from selected source role")
    return value


def _resolve_refs(model, roles):
    currencies = model.cross_asset.currencies
    ir_role = roles.get("lgmcalibration")
    simulation_role = roles.get("simulation")
    if ir_role is None or simulation_role is None or roles.get("fxcalibration") is None:
        raise UnsupportedInputError("ORE must select lgmcalibration, fxcalibration and simulation markets")
    model_discounts = []
    scenario_discounts = []
    for currency in currencies:
        ir_ref = ir_role.objects["DiscountingCurves"].values.get(currency)
        sim_ref = simulation_role.objects["DiscountingCurves"].values.get(currency)
        if ir_ref is None or sim_ref is None:
            raise UnsupportedInputError(f"selected ORE roles lack discounting for {currency}")
        model_discounts.append((currency, _yield_reference(ir_ref, "LGM calibration discount", currency)))
        scenario_discounts.append((currency, _yield_reference(sim_ref, "simulation discount", currency)))

    # Index identities are declared by Simulation/Market/Indices. Their role
    # and full Yield reference are retained for downstream product lanes.
    return tuple(model_discounts), tuple(scenario_discounts)
