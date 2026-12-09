"""Mixed cash holdings, swaps, FX forwards and scoped bond financing on one grid.

All data are synthetic, including the agreement/netting attestations.
This is uncollateralized static-credit exposure with selected mark bases,
not a verified GMRA or native ORE closeout comparison.
"""
from dataclasses import replace
from datetime import date
from math import floor

import numpy as np

from ingot import (
    BondForwardContract,
    BondRepoContract,
    CrossProductNettingAttestation,
    FinancingExposureAttribution,
    MixedAssetLgmRequest,
    NativeCreditConfiguration,
    Portfolio,
    ScheduleTerms,
    run_mixed_asset_lgm,
)

# Reuse the public cash-holding lesson's complete synthetic market and
# portfolio. No test fixtures, saved outputs or external input files.
from native_mixed_bond_xva import build_request as build_holdings_request


def build_request() -> MixedAssetLgmRequest:
    base = build_holdings_request()
    asof = base.context.asof
    usd_curve = next(c for c in base.market.curves if c.curve_id == "USD-discount")
    # Distinct security, financing carry and payoff discount curve roles,
    # sharing the same USD stochastic rate state with deterministic basis.
    usd_roles = tuple(
        replace(
            usd_curve,
            curve_id=curve_id,
            knots=tuple((d, df if d == asof else df * scale)
                        for d, df in usd_curve.knots),
        )
        for curve_id, scale in (
            ("USD-security", .997),
            ("USD-income", .989),
            ("USD-payoff", 1.003),
        )
    )
    market = replace(base.market, curves=base.market.curves + usd_roles)

    held, _source_bond = base.bonds
    reference_bond = replace(
        held,
        trade_id="nested-forward-security",
        holdings=1.,
        settlement_days=0,
        reference_curve_id="USD-security",
        income_curve_id="USD-income",
    )
    forward = BondForwardContract(
        trade_id="USD-bond-forward",
        bond=reference_bond,
        forward_maturity=date(2017, 2, 6),
        settlement_type="Cash",
        strike=98.,
        strike_unit="per100",
        price_basis="dirty",
        long_in_forward=True,
        discount_curve_id="USD-payoff",
        cash_settlement_date=date(2017, 2, 13),
        compensation_amount=125.,
        compensation_date=date(2016, 8, 5),
    )

    # An already funded repo has a future coupon stream and final
    # principal repayment; no new initial cash exchange is generated.
    funding = ScheduleTerms(
        start=date(2016, 1, 4),
        end=date(2017, 9, 5),
        tenor="3M",
        calendar="US",
        convention="MF",
        term_convention="MF",
        rule="Forward",
        end_of_month=False,
        payment_lag=0,
        payment_calendar="US",
        payment_convention="MF",
        coupon_day_count="A365F",
        notional=225_000.,
        payer=True,
        fixed_rate=.025,
    )
    cash_repo = BondRepoContract(
        trade_id="USD-cash-repo",
        bond=replace(reference_bond, trade_id="nested-cash-repo-security"),
        cash_leg=funding,
        include_security_leg=False,
    )
    retained_repo = BondRepoContract(
        trade_id="USD-retained-repo",
        bond=replace(reference_bond, trade_id="nested-retained-repo-security"),
        cash_leg=replace(funding, notional=220_000.),
        include_security_leg=True,
    )

    # One security ISSUE may appear in multiple positions. Explicit
    # position lot IDs prevent counting the same lot in both a separate
    # holding and an included-security repo.
    holdings_attributions = tuple(
        replace(row, security_position_id=lot)
        for row, lot in zip(
            base.bond_attributions,
            ("investment-lot-1", "source-envelope-lot"),
            strict=True,
        )
    )
    financing = (
        FinancingExposureAttribution(
            trade_id=forward.trade_id,
            counterparty="Dealer-A",
            netting_set="Dealer-A-unsecured",
            agreement_id="Dealer-A-bond-forward-agreement",
            provenance="synthetic cross-product agreement",
            closeout_basis="forward_cash_payoff",
            allow_frozen_cash_receivable=True,
        ),
        FinancingExposureAttribution(
            trade_id=cash_repo.trade_id,
            counterparty="Dealer-A",
            netting_set="Dealer-A-unsecured",
            agreement_id="Dealer-A-cash-funding-agreement",
            provenance="synthetic unsecured cash-only funding basis",
            closeout_basis="repo_cash_only_unsecured",
        ),
        FinancingExposureAttribution(
            trade_id=retained_repo.trade_id,
            counterparty="Repo-Dealer",
            netting_set="Repo-Dealer-separate",
            agreement_id="Repo-Dealer-termination-agreement",
            provenance="synthetic ORE-style security-inclusive mark basis",
            closeout_basis="repo_cash_plus_security_ore_termination",
            security_position_id="repo-lot-2",
        ),
    )
    attestation = CrossProductNettingAttestation(
        netting_set="Dealer-A-unsecured",
        counterparty="Dealer-A",
        financing_agreement_ids=(
            "Dealer-A-bond-forward-agreement",
            "Dealer-A-cash-funding-agreement",
        ),
        provenance="synthetic explicit agreement to combine these financing "
                   "obligations with the dealer's swap/FX net",
    )

    dealer_credit = base.derivative_credit.netting_sets[0]
    repo_credit = replace(
        dealer_credit,
        counterparty="Repo-Dealer",
        netting_set="Repo-Dealer-separate",
        counterparty_curve=replace(
            dealer_credit.counterparty_curve,
            obligor="Repo-Dealer",
            rates=(.035, .035),
        ),
    )
    # Preserve the original derivative credit specification exactly when
    # widening the contractual credit book. The envelope is independent.
    contractual_credit = NativeCreditConfiguration(
        netting_sets=(dealer_credit, repo_credit),
    )
    envelope_credit = NativeCreditConfiguration(
        netting_sets=base.envelope_credit.netting_sets + (repo_credit,),
    )
    return replace(
        base,
        market=market,
        portfolio=Portfolio(
            trades=base.portfolio.trades + (forward, cash_repo, retained_repo),
        ),
        bond_attributions=holdings_attributions,
        financing_attributions=financing,
        cross_product_netting_attestations=(attestation,),
        contractual_credit=contractual_credit,
        envelope_credit=envelope_credit,
    )


def check_contractual_credit(request, result):
    """Independent sum-then-clip, nearest-rank PFE and survival integration."""
    exposure = result.contractual_exposure
    dates = exposure.raw_cube.dates
    raw = exposure.raw_cube.marks.array
    deflated = exposure.deflated_cube.values.array
    rank = floor(request.scenario.pfe_quantile * (raw.shape[1] - 1) + .5)
    for credit in request.contractual_credit.netting_sets:
        row_indices = [i for i, net in enumerate(exposure.assignments.netting_sets)
                       if net == credit.netting_set]
        for cube, profiles in ((raw, exposure.profiles),
                               (deflated, exposure.deflated_profiles)):
            net = np.sum(cube[row_indices], axis=0)
            epe = np.maximum(net, 0.).mean(axis=0)
            ene = np.maximum(-net, 0.).mean(axis=0)
            pfe = np.maximum(np.sort(net, axis=0)[rank], 0.)
            actual = profiles[credit.netting_set]
            for measured, expected in ((actual.epe, epe), (actual.ene, ene),
                                       (actual.pfe, pfe)):
                np.testing.assert_allclose(measured, expected, rtol=1e-12, atol=2e-7)

        # epe/ene are now the deflated exposure; no second discounting.
        cp_survival = np.asarray([credit.counterparty_curve.survival(d) for d in dates])
        own_survival = np.asarray([credit.own_curve.survival(d) for d in dates])
        cva = (1 - credit.counterparty_recovery) * np.sum(
            epe[1:] * (cp_survival[:-1] - cp_survival[1:]))
        dva = (1 - credit.own_recovery) * np.sum(
            ene[1:] * (own_survival[:-1] - own_survival[1:]))
        actual = result.contractual_xva.by_netting_set[credit.netting_set]
        np.testing.assert_allclose((actual.cva, actual.dva), (cva, dva),
                                   rtol=1e-12, atol=1e-8)


def print_xva(label, xva):
    print(label, "(GBP):")
    for net, row in xva.by_netting_set.items():
        print(f"  {net}: CVA {row.cva:,.2f}; DVA {row.dva:,.2f}")


def main():
    request = build_request()
    result = run_mixed_asset_lgm(request=request)
    dates = result.paths.grid.calendar_dates
    print(f"One grid: {len(dates)} dates; {len(result.paths.path_ids)} paths; "
          f"{result.paths.base_currency} reporting")
    print_xva("Ordinary swap/FX derivative XVA", result.derivative_xva)
    print_xva("Contractual derivative + financing XVA", result.contractual_xva)
    print_xva("Hypothetical source-envelope comparator ONLY", result.envelope_xva)
    print("Signed, raw financing initial marks (GBP):")
    for trade_id, marks in zip(result.financing_marks.trade_ids,
                               result.financing_marks.marks.array, strict=True):
        print(f"  {trade_id}: {marks[0, 0]:,.2f}")
    receipt = result.forward_payoff_receipts["USD-bond-forward"]
    print(f"Forward payoff fixes {receipt.fixing_date}, settles {receipt.payment_date}; "
          f"mean local USD payoff {receipt.signed_local_amount.mean():,.2f}")
    for trade_id, repo in result.repo_mark_receipts.items():
        print(f"  {trade_id}: {repo.mark_basis}, repays {repo.repayment_date}; "
              f"initial USD cash {repo.cash_local_marks.array[0, 0]:,.2f}, "
              f"security {repo.security_local_marks.array[0, 0]:,.2f}")
        repay = dates.index(repo.repayment_date)
        assert not np.any(repo.cash_local_marks.array[repay:])
        assert not np.any(repo.security_local_marks.array[repay:])
    expiry = dates.index(receipt.payment_date)
    forward_row = result.financing_marks.trade_ids.index(receipt.trade_id)
    assert not np.any(result.financing_marks.marks.array[forward_row, :, expiry:])
    check_contractual_credit(request=request, result=result)
    print("Independent contractual netting, profiles and static CVA/DVA: PASS")

    # Additional financing events can change the generated path grid.
    # Freeze the union grid before testing the ordinary derivative scope.
    old_book = build_holdings_request()
    old_book = replace(old_book, scenario=replace(old_book.scenario,
                                                  observation_dates=dates))
    ordinary = run_mixed_asset_lgm(request=old_book)
    np.testing.assert_array_equal(ordinary.derivative_exposure.raw_cube.marks.array,
                                  result.derivative_exposure.raw_cube.marks.array)
    assert ordinary.derivative_xva == result.derivative_xva
    print("Same-grid ordinary derivative marks and XVA: unchanged")


if __name__ == "__main__":
    main()
