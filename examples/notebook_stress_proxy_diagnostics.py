"""Optional proxy-educational diagnostics for notebook 21.

This reconstructs a fit from the public search receipt using implementation
helpers. It is not a production API, an additional pricing run or a gate;
the notebook's stress search does not depend on it.
"""
import numpy as np
import pandas as pd
from IPython.display import display

from ingot.stress._search_geometry import ProposalGeometry
from ingot.stress._search_surrogate import fit_ridge_models, model_metrics


def reconstruct_initial_proxy(*, result, domain):
    """Check the frozen initial surrogate against the actual receipt."""
    geometry = ProposalGeometry(domain=domain)

    def exact_labels(result, stage):
        rows = [
            attempt.evaluation
            for attempt in result.attempts
            if attempt.request.stage == stage
        ]
        assert all(row is not None for row in rows)
        shocks = np.asarray([row.coordinates for row in rows])
        losses = np.asarray([row.loss for row in rows])
        return geometry.latent(points=shocks), losses


    train_z, train_loss = exact_labels(result=result, stage="training")
    holdout_z, holdout_loss = exact_labels(result=result, stage="holdout")
    verify_z, verify_loss = exact_labels(result=result, stage="verification")

    zero = (0.0,) * len(domain.factor_keys)
    base_origin = (
        geometry.latent(points=[zero])[0]
        if domain.contains(values=zero)
        else None
    )
    initial_models = fit_ridge_models(
        points=train_z,
        losses=train_loss,
        base_origin=base_origin,
    )

    assert np.linalg.matrix_rank(train_z - base_origin) == geometry.dimension
    assert len(train_loss) == 32 and len(holdout_loss) == 8
    assert len(verify_loss) == 8

    model_rows = []
    for model in initial_models:
        maximum, rmse = model_metrics(
            model=model, points=holdout_z, actual=holdout_loss,
        )
        diagnostic = next(
            row for row in result.proxy_diagnostics
            if row.name == model.name
        )
        assert np.isclose(maximum, diagnostic.heldout_max_absolute_error)
        assert np.isclose(rmse, diagnostic.heldout_rmse)

        model_rows.append({
            "Model": model.name,
            "Coefficients": len(model.coefficients),
            "Held-out RMSE (£)": rmse,
            "Held-out maximum error (£)": maximum,
        })

    model_table = pd.DataFrame(model_rows).sort_values(
        by=["Held-out maximum error (£)", "Held-out RMSE (£)", "Model"],
    )
    display(model_table.round(2))
    print(f"Effective dimensions: {geometry.dimension}")
    print(f"Training target scale: £{initial_models[0].scale:,.2f}")
    print(f"Selected family: {result.selected_proxy}")

    selected_model = next(
        model for model in initial_models
        if model.name == result.selected_proxy
    )
    assert selected_model.name == model_table.iloc[0]["Model"]
    return selected_model, holdout_z, holdout_loss, verify_z, verify_loss

