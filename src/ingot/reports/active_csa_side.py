"""Native report schema for active source collateral and disabled CVA sensitivity."""
from ingot.conventions.daycounts import year_fraction
from ingot.reports.schema import csv_report


def render_active_csa_side_reports(net, dates, expected, cv, fl):
    """Render adjustment totals, intervals and collateral on default dates."""
    if not len(expected) == len(cv) == len(fl) == len(dates) - 1:
        raise ValueError("active collateral report intervals differ from source dates")
    csv_rows=[(net,'#N/A','#N/A','#N/A','#N/A',f'{sum(cv):.4f}','#N/A',f'{sum(fl):.4f}')]
    colva_running = floor_running = 0.0
    for i,day in enumerate(dates[1:]):
        colva_running += cv[i]
        floor_running += fl[i]
        csv_rows.append((net,day.isoformat(),f'{year_fraction("ACT/ACT",dates[0],day):.4f}',
                         f'{expected[i]:.4f}',f'{cv[i]:.4f}',f'{colva_running:.4f}',
                         f'{fl[i]:.4f}',f'{floor_running:.4f}'))
    return {'COLVA':float(sum(cv)),'CollateralFloor':float(sum(fl))}, {
        f'colva_nettingset_{net}.csv':csv_report(('NettingSet','Date','Time','CollateralBalance',
            'COLVA Increment','COLVA','CollateralFloor Increment','CollateralFloor'),csv_rows),
        f'cva_sensitivity_nettingset_{net}.csv':csv_report(('NettingSet','Time',
            'CvaHazardRateSensitivity','CvaSpreadSensitivity'),[])}
