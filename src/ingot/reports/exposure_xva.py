"""Serialize computed exposure, XVA and provenance rows as one report bundle."""
from __future__ import annotations

import csv
from datetime import date
from io import StringIO
from types import MappingProxyType
from typing import Mapping, Sequence

from ingot.errors import UnsupportedInputError
from ingot.reports.exposure import ExposureRow, render_netting_exposure, render_trade_exposure
from ingot.reports.xva import XvaRow, render_xva


def render_exposure_xva_bundle(
    *,
    asof: date,
    maturity: date,
    reporting_currency: str,
    netting_rows: Mapping[str, Sequence[ExposureRow]],
    trade_rows: Mapping[str, Sequence[ExposureRow]],
    xva_rows: Sequence[XvaRow],
    status_fields: Sequence[tuple[str, str]],
    source_sha256: Sequence[tuple[str, str]],
) -> Mapping[str, str]:
    """Render typed ORE-compatible profiles and diagnostic metadata."""
    if not netting_rows or not trade_rows or not xva_rows:
        raise UnsupportedInputError("exposure/XVA report bundle requires computed rows")
    if len({name for name, _value in status_fields}) != len(status_fields):
        raise UnsupportedInputError("exposure/XVA status field names must be unique")
    if len({name for name, _value in source_sha256}) != len(source_sha256):
        raise UnsupportedInputError("exposure/XVA provenance source names must be unique")
    output: dict[str, str] = {}
    for netting_set, rows in netting_rows.items():
        output[f"exposure_nettingset_{netting_set}.csv"] = render_netting_exposure(
            asof, maturity, reporting_currency, rows)
    for trade_id, rows in trade_rows.items():
        output[f"exposure_trade_{trade_id}.csv"] = render_trade_exposure(
            asof, maturity, reporting_currency, rows)
    output["xva_diagnostic.csv"] = render_xva(reporting_currency, xva_rows)
    metadata = StringIO(newline="")
    writer = csv.writer(metadata, lineterminator="\n")
    writer.writerow(("#Field", "Value"))
    writer.writerows(status_fields)
    writer.writerow(("#SourceSHA256", ""))
    writer.writerows(source_sha256)
    output["run_status.csv"] = metadata.getvalue()
    return MappingProxyType(output)


__all__ = ["render_exposure_xva_bundle"]
