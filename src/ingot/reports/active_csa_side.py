"""Native report schema for active source collateral and disabled CVA sensitivity."""
from ingot.conventions.daycounts import year_fraction
from ingot.reports.schema import csv_report, native_fixed_four


def render_active_csa_side_reports(net, dates, expected, cv, fl, *, native_ties=False):
    """Render adjustment totals, intervals and collateral on default dates."""
    if not len(expected) == len(cv) == len(fl) == len(dates) - 1:
        raise ValueError("active collateral report intervals differ from source dates")
    def fixed(value):
        if not native_ties:
            return f"{value:.4f}"
        mark = native_fixed_four(value)
        return "0.0000" if mark == "-0.0000" else mark

    csv_rows=[(net,'#N/A','#N/A','#N/A','#N/A',fixed(sum(cv)),'#N/A',fixed(sum(fl)))]
    colva_running = floor_running = 0.0
    for i,day in enumerate(dates[1:]):
        colva_running += cv[i]
        floor_running += fl[i]
        csv_rows.append((net,day.isoformat(),fixed(year_fraction("ACT/ACT",dates[0],day)),
                         fixed(expected[i]),fixed(cv[i]),fixed(colva_running),
                         fixed(fl[i]),fixed(floor_running)))
    return {'COLVA':float(sum(cv)),'CollateralFloor':float(sum(fl))}, {
        f'colva_nettingset_{net}.csv':csv_report(('NettingSet','Date','Time','CollateralBalance',
            'COLVA Increment','COLVA','CollateralFloor Increment','CollateralFloor'),csv_rows),
        f'cva_sensitivity_nettingset_{net}.csv':csv_report(('NettingSet','Time',
            'CvaHazardRateSensitivity','CvaSpreadSensitivity'),[])}
