"""Parse selected ORE curve quote identifiers into typed helper fields."""
from __future__ import annotations

import re

from ingot.errors import UnsupportedInputError


def resolve_quote_key_fields(
    quote_id: str, segment_type: str, curve_id: str, currency: str,
    *, allow_curve_id_mismatch: bool = False,
) -> tuple[str, int | None, str | None, str | None, int | None, str | None,
           tuple[str, str] | None]:
    """Decode tenor and instrument fields from the selected ORE quote key."""
    parts = quote_id.split("/")
    if not parts or not parts[-1].strip():
        raise UnsupportedInputError(f"selected quote {quote_id!r} has no tenor")
    if segment_type.lower() == "zero":
        if (len(parts) != 6 or parts[0].upper() != "ZERO" or parts[1].upper() != "RATE"
                or (parts[3] != curve_id and not allow_curve_id_mismatch)
                or parts[2].upper() != currency):
            raise UnsupportedInputError(
                f"zero quote {quote_id!r} does not bind to selected curve {curve_id}")
        return parts[-1], None, parts[4], None, None, None, None
    if segment_type == "Deposit":
        if (len(parts) not in {5, 6} or parts[0].upper() != "MM" or parts[1].upper() != "RATE"
                or parts[2].upper() != currency):
            raise UnsupportedInputError(
                f"deposit quote {quote_id!r} must bind its currency and forward start")
        start_match = re.fullmatch(r"(\d+)D", parts[-2].strip().upper())
        if start_match is None:
            raise UnsupportedInputError(
                f"deposit quote {quote_id!r} must encode a day-based forward start")
        return parts[-1], int(start_match.group(1)), None, None, None, parts[-1], None
    if segment_type == "Future":
        from ingot.adapters.ore_future_inputs import decode_future_quote_key
        decode_future_quote_key(quote_id, currency)
        return parts[-1], None, None, None, None, None, None
    if segment_type == "FRA":
        if (len(parts) == 5 and parts[0].upper() == "IMM_FRA"
                and parts[1].upper() == "RATE" and parts[2].upper() == currency):
            try:
                first, second = int(parts[3]), int(parts[4])
            except ValueError as exc:
                raise UnsupportedInputError(f"IMM FRA quote {quote_id!r} has invalid IMM indexes") from exc
            if first < 0 or second <= first:
                raise UnsupportedInputError(f"IMM FRA quote {quote_id!r} has invalid IMM indexes")
            # IMM_FRA has no tenor in its key. The downstream source recipe
            # binds the helper to the configured FRA index and passes the
            # IMM counters directly to QuantLib, as ORE YieldCurve does.
            return "IMM", None, None, None, None, "IMM", None
        if (len(parts) != 5 or parts[0].upper() != "FRA" or parts[1].upper() != "RATE"
                or parts[2].upper() != currency):
            raise UnsupportedInputError(f"FRA quote {quote_id!r} has an invalid ORE key")
        return parts[-1], None, None, parts[-2], None, parts[-1], None
    if segment_type == "Swap":
        if (len(parts) != 6 or parts[0].upper() != "IR_SWAP" or parts[1].upper() != "RATE"
                or parts[2].upper() != currency):
            raise UnsupportedInputError(f"swap quote {quote_id!r} has an invalid ORE key")
        start = re.fullmatch(r"(\d+)D", parts[-3].strip().upper())
        if start is None:
            raise UnsupportedInputError(
                f"swap quote {quote_id!r} has an unsupported start tenor")
        return parts[-1], None, None, None, int(start.group(1)), parts[-2], None
    if segment_type == "Tenor Basis Swap":
        if (len(parts) not in {6, 7} or parts[0].upper() != "BASIS_SWAP"
                or parts[1].upper() != "BASIS_SPREAD" or parts[4].upper() != currency):
            raise UnsupportedInputError(f"basis quote {quote_id!r} has an invalid ORE key")
        return parts[-1], None, None, None, None, None, (parts[2], parts[3])
    if segment_type == "OIS":
        if (len(parts) not in {6, 7} or parts[0].upper() != "IR_SWAP" or parts[1].upper() != "RATE"
                or parts[2].upper() != currency):
            raise UnsupportedInputError(f"OIS quote {quote_id!r} has an invalid or dated ORE key")
        start = re.fullmatch(r"(\d+)D", parts[-3].strip().upper())
        tenor = parts[-1].strip().upper()
        if (start is None or parts[-2].strip().upper() != "1D"
                or re.fullmatch(r"(?:\d+[DWMY])+", tenor) is None):
            raise UnsupportedInputError(
                f"OIS quote {quote_id!r} must be a standard tenor-based overnight swap, not dated OIS")
        return (parts[-1], None, None, None, int(start.group(1)), parts[-2], None)
    raise UnsupportedInputError(
        f"selected quote {quote_id!r} has unsupported segment {segment_type!r}")


__all__ = ["resolve_quote_key_fields"]
