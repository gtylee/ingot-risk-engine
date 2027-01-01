"""Synchronous curve recipe reads retain source and override isolation."""
import os
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from ingot.adapters import ore_curve_inputs as inputs
from ingot.errors import UnsupportedInputError


def test_private_curve_documents_are_current_and_never_receive_overlay(tmp_path, monkeypatch):
    config = tmp_path / "curveconfig.xml"
    conventions = tmp_path / "conventions.xml"
    overlay = tmp_path / "overlay.xml"
    config.write_text("<CurveConfiguration><YieldCurves/></CurveConfiguration>")
    conventions.write_text("<Conventions/>")
    overlay.write_text("<CurveConfiguration><YieldCurves><YieldCurve><CurveId>A</CurveId>"
                       "<Currency>EUR</Currency></YieldCurve></YieldCurves></CurveConfiguration>")
    request = SimpleNamespace(curve_config_file=config, conventions_file=conventions,
                              validate_sources_current=lambda: None)
    reads = []
    parse = ET.fromstring

    def count(raw):
        reads.append(raw)
        return parse(raw)

    monkeypatch.setattr(ET, "fromstring", count)
    with pytest.raises(ET.ParseError), inputs.reuse_curve_inputs():
        for _ in range(2):
            assert inputs.resolve_curve_specs(request, set()) == {}
        assert reads == [config.read_bytes(), conventions.read_bytes()]
        request.curve_config_override_file = overlay
        with pytest.raises(UnsupportedInputError, match="no curve segments"):
            inputs.resolve_curve_specs(request, {"A"})
        request.curve_config_override_file = None
        with pytest.raises(UnsupportedInputError, match="missing"):
            inputs.resolve_curve_specs(request, {"A"})
        stat = conventions.stat()
        conventions.write_text("<Conventions!>")
        os.utime(conventions, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert conventions.stat().st_size == stat.st_size
        inputs.resolve_curve_specs(request, set())
    assert inputs._curve_parser.get() is None
    from ingot.adapters.market_inputs.ore_market_csv import _bound_records
    assert _bound_records.get() is None
