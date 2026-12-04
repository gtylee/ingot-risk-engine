"""Small orchestration boundary for the supported ORE-compatible run."""
from pathlib import Path

from ingot.adapters.ore_input import read_request
from ingot.market import compile_cashflows
from ingot.pricing import price
from ingot.reports.ore_csv import write_reports


def run(ore_xml: Path):
    """Parse, compile, price and report one request.

    Parsing/compilation/pricing complete before any report is written, so an
    unsupported or invalid request cannot leave misleading partial outputs.
    """
    request = read_request(Path(ore_xml))
    flows = compile_cashflows(request)
    result = price(request, flows)
    write_reports(result, request.output_dir, request.reports)
    return result
