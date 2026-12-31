"""ORE multi-trade cube serializers with bounded row streaming."""
from __future__ import annotations

import csv
from io import StringIO
from itertools import repeat
from xml.etree import ElementTree as ET

import numpy as np

from ingot.exposure.kernels import DiscountedMarkCube, NettingAssignments, TradeMarkCube
from ingot.exposure.native_paired_closeout import NativeRawCloseoutCube
from ingot.reports.chunks import ReportChunks, text_chunks
from ingot.reports.schema import native_fixed_four


_PATH_ROW_BLOCK = 2048


def _stored_matrix(cube: DiscountedMarkCube, *, double_precision: bool = False) -> np.ndarray:
    if not isinstance(cube, DiscountedMarkCube):
        raise TypeError("ORE cube publication requires once-deflated cube values")
    if cube.path_ids != tuple(range(len(cube.path_ids))):
        raise ValueError("ORE cube samples must be contiguous zero-based path identities")
    if type(double_precision) is not bool:
        raise TypeError("ORE cube precision must be an explicit boolean")
    values = cube.values.array
    if double_precision and values.dtype != np.dtype(np.float64):
        raise ValueError("ORE double cube requires float64 storage")
    # Check one trade at a time rather than copying the complete cube to
    # float32. The immutable values owner remains shared by the report views.
    if any(not np.all(trade[:, 0] == trade[0, 0]) or (
            not double_precision and not np.array_equal(trade, trade.astype(np.float32))) for trade in values):
        precision = "float64" if double_precision else "float32"
        raise ValueError(f"ORE cube requires stored {precision} values and path-independent t0")
    return values


def _quoted_prefix(identifier: str, label: str) -> str:
    # Use the existing CSV dialect for the only two fields that can require
    # quoting. In particular, a quote, comma or embedded newline in an ID
    # must retain csv.writer's exact escaping and terminator semantics.
    with StringIO(newline="") as buffer:
        csv.writer(buffer, lineterminator="\n").writerow((identifier, label))
        return buffer.getvalue()[:-1] + ","


def _ore_fixed_mark_positive_zero(value):
    mark = native_fixed_four(value)
    # CSVFileReport canonicalizes a rounded zero, not the stored mark.
    return "0.0000" if mark == "-0.0000" else mark


def _report_lines(ids, labels, matrix, dates, paths, *, future_depth_by_id=None, format_mark=None,
                  future_cashflow_depths=None):
    yield "#Id,NettingSet,DateIndex,Date,Sample,Depth,Value\n"
    prefixes = tuple(_quoted_prefix(identifier, label)
                     for identifier, label in zip(ids, labels, strict=True))
    for i, prefix in enumerate(prefixes):
        value = matrix[i][0, 0]
        yield f"{prefix}0,{dates[0]},0,0,{format_mark(value) if format_mark else f'{value:.4f}'}\n"
    # The sample axis is already validated contiguous. Preformat invariant
    # suffixes once per path, not once per trade/date. Each row conversion
    # allocates at most one bounded block of Python float scalars.
    suffixes = tuple(f"{path + 1},0," for path in paths)
    for i, prefix in enumerate(prefixes):
        for d, day in enumerate(dates[1:], 1):
            dated_prefix = f"{prefix}{d},{day},"
            depth=(future_depth_by_id or {}).get(ids[i],0)
            for start in range(0, len(paths), _PATH_ROW_BLOCK):
                stop = min(start + _PATH_ROW_BLOCK, len(paths))
                block = matrix[i][start:stop, d].tolist()
                for path, (suffix, value) in enumerate(
                    zip(suffixes[start:stop], block, strict=True), start,
                ):
                    mark = format_mark(value) if format_mark else f"{value:.4f}"
                    yield f"{dated_prefix}{suffix.replace(',0,', f',{depth},')}{mark}\n"
                    if future_cashflow_depths is not None:
                        for level, flow in enumerate(future_cashflow_depths[i, path, d - 1], 1):
                            amount = format_mark(flow) if format_mark else f"{flow:.4f}"
                            yield f"{dated_prefix}{path + 1},{level},{amount}\n"


def stream_ore_cube_reports(cube: DiscountedMarkCube,
                            assignments: NettingAssignments, *, future_depth_by_id=None, native_ties=False,
                            double_precision: bool = False, canonical_display_zero: bool = False,
                            future_cashflow_depths: np.ndarray | None = None,
                            raw_requested: bool = True, net_requested: bool = True,
                            ) -> tuple[ReportChunks | None, ReportChunks | None]:
    """Capture only requested cube outputs and stream the existing CSV rows."""
    if not (raw_requested or net_requested):
        return None, None
    if canonical_display_zero and (not native_ties or double_precision):
        raise ValueError("canonical display zero requires native fixed binary32 cube rendering")
    values = _stored_matrix(cube, double_precision=double_precision)
    if future_cashflow_depths is not None and (
            future_depth_by_id is not None
            or future_cashflow_depths.shape != (*values.shape[:2], values.shape[2] - 1, 2)
            or future_cashflow_depths.flags.writeable):
        raise ValueError("ORE raw cashflow depths must be immutable and follow the default cube axes")
    if assignments.trade_ids != cube.trade_ids:
        raise ValueError("cube netting assignments differ from stored trade identities")
    ids, labels = cube.trade_ids, assignments.netting_sets
    dates, paths = tuple(day.isoformat() for day in cube.dates), cube.path_ids
    format_mark = (_ore_fixed_mark_positive_zero if canonical_display_zero
                   else native_fixed_four if native_ties else None)
    raw = (ReportChunks(lambda: text_chunks(_report_lines(ids, labels, values, dates, paths,
        future_depth_by_id=future_depth_by_id, format_mark=format_mark,
        future_cashflow_depths=future_cashflow_depths))) if raw_requested else None)
    net = None
    if net_requested:
        nets = tuple(sorted(set(assignments.netting_sets)))
        dtype = np.float64 if double_precision else np.float32
        net_values = np.stack([
            np.sum(values[[i for i, value in enumerate(assignments.netting_sets) if value == net]],
                   axis=0, dtype=float).astype(dtype, copy=False)
            for net in nets
        ])
        # Preserve the exact native summation/cast boundary, but detach the net
        # matrix to immutable storage before handing its deferred writer over.
        net_values = np.frombuffer(net_values.tobytes(), dtype=dtype).reshape(net_values.shape)
        net = ReportChunks(lambda: text_chunks(_report_lines(nets, ("",) * len(nets),
            net_values, dates, paths, future_depth_by_id=future_depth_by_id, format_mark=format_mark)))
    return raw, net


def _paired_raw_marks(cube, closeout_raw_cube):
    if (not isinstance(closeout_raw_cube, (TradeMarkCube, NativeRawCloseoutCube))
            or closeout_raw_cube.trade_ids!=cube.trade_ids
            or closeout_raw_cube.dates!=cube.dates
            or closeout_raw_cube.path_ids!=cube.path_ids
            or closeout_raw_cube.identity!=cube.identity):
        raise ValueError("paired raw cube inputs must share exact source trade/date/path axes")
    closeout=closeout_raw_cube.marks.array
    if (closeout.dtype != np.float32
            and not np.array_equal(closeout[:, :, 1:], closeout[:, :, 1:].astype(np.float32))):
        raise ValueError("paired closeout raw marks must retain native float32 storage values")
    return closeout


def stream_ore_paired_raw_cube(cube: DiscountedMarkCube,
                               closeout_raw_cube,
                               assignments: NettingAssignments, *, native_ties=False,
                               future_cashflow_depths: np.ndarray | None = None) -> ReportChunks:
    """Stream default PV, raw paired closeout PV, and optional signed deflated flows."""
    values=_stored_matrix(cube)
    if assignments.trade_ids != cube.trade_ids:
        raise ValueError("paired raw cube assignments must match source trades")
    format_mark = native_fixed_four if native_ties else None
    closeout = _paired_raw_marks(cube, closeout_raw_cube)
    if future_cashflow_depths is not None and (
            future_cashflow_depths.shape != (*values.shape[:2], values.shape[2] - 1, 2)
            or future_cashflow_depths.flags.writeable):
        raise ValueError("ORE paired raw cashflows must be immutable and follow the default cube axes")
    ids,labels=cube.trade_ids,assignments.netting_sets
    dates=tuple(day.isoformat() for day in cube.dates)
    paths=cube.path_ids
    prefixes=tuple(_quoted_prefix(identifier,label)
                   for identifier,label in zip(ids,labels,strict=True))

    def lines():
        yield "#Id,NettingSet,DateIndex,Date,Sample,Depth,Value\n"
        for i,prefix in enumerate(prefixes):
            value = values[i, 0, 0]
            mark = format_mark(value) if format_mark else f"{value:.4f}"
            yield f"{prefix}0,{dates[0]},0,0,{mark}\n"
        sample_prefixes = tuple(f"{path + 1}," for path in paths)
        formatter = format_mark or (lambda value: f"{value:.4f}")
        for i, prefix in enumerate(prefixes):
            for d, day in enumerate(dates[1:], 1):
                dated_prefix = f"{prefix}{d},{day},"
                for start in range(0, len(paths), _PATH_ROW_BLOCK):
                    stop = min(start + _PATH_ROW_BLOCK, len(paths))
                    defaults = values[i, start:stop, d].tolist()
                    closeouts = closeout[i, start:stop, d].tolist()
                    prefixes_block = sample_prefixes[start:stop]
                    if future_cashflow_depths is None:
                        for sample, default, paired in zip(prefixes_block, defaults, closeouts, strict=True):
                            lead = dated_prefix + sample
                            yield f"{lead}0,{formatter(default)}\n{lead}1,{formatter(paired)}\n"
                        continue
                    flows = future_cashflow_depths[i, start:stop, d - 1]
                    # Bit equality distinguishes positive zero from negative zero.
                    if flows.dtype == np.float32 and not flows.view(np.uint32).any():
                        flow_marks = repeat(("0.0000", "0.0000"), stop - start)
                    else:
                        flow_marks = ((formatter(positive), formatter(negative))
                                      for positive, negative in flows.tolist())
                    for sample, default, paired, (positive, negative) in zip(
                            prefixes_block, defaults, closeouts, flow_marks, strict=True):
                        lead = dated_prefix + sample
                        yield (f"{lead}0,{formatter(default)}\n{lead}1,{formatter(paired)}\n"
                               f"{lead}2,{positive}\n{lead}3,{negative}\n")
    return ReportChunks(lambda:text_chunks(lines()))


def stream_ore_net_cube_with_collateral(cube: DiscountedMarkCube,
                                       assignments: NettingAssignments,
                                       active_exposures, *, closeout_depth=False, native_ties=False,
                                       inactive_future=None) -> ReportChunks:
    """Stream ORE's netted cube, substituting computed active-CSA exposure.

    The native netted cube contains the post-VM, post-MPOR net exposure for
    active agreements and summed default NPVs (plus paired signed gaps when
    supplied) for inactive agreements.
    Its as-of values remain the uncollateralised net NPV.
    """
    values = _stored_matrix(cube)
    if assignments.trade_ids != cube.trade_ids:
        raise ValueError("cube netting assignments differ from stored trade identities")
    nets = tuple(sorted(set(assignments.netting_sets)))
    inactive = inactive_future or {}
    if set(inactive) - set(nets) or set(inactive) & set(active_exposures):
        raise ValueError("inactive net exposures must match distinct source netting sets")
    net_values = []
    for net in nets:
        members = [i for i, label in enumerate(assignments.netting_sets) if label == net]
        active = active_exposures.get(net)
        if active is not None:
            future = getattr(active, "stored_exposure_array", None)
            if future is None:
                future = active.stored_exposure
        else:
            future = inactive.get(net)
        if future is None:
            raw = np.sum(values[members], axis=0, dtype=float).astype(np.float32)
        else:
            path_values = np.asarray(future, dtype=np.float32).T
            if path_values.shape != (len(cube.path_ids), len(cube.dates) - 1):
                raise ValueError("net exposure does not match the source cube axes")
            # Only the uncollateralised t0 is needed. A two-date slice keeps
            # NumPy's original non-contiguous trade reduction order even
            # for a single path (a contiguous vector may sum pairwise).
            opening = np.sum(values[members, :, :2], axis=0, dtype=float)[:, 0]
            raw = np.empty(values.shape[1:], dtype=np.float32)
            raw[:, 0] = opening
            raw[:, 1:] = path_values
        # The old generic net writer re-summed one float32 net through a
        # float64 sum seeded by +0. Preserve its exact zero-sign semantics.
        np.add(raw, np.float32(0.0), out=raw)
        if not np.isfinite(raw).all():
            raise ValueError("net exposure must contain finite float32 marks")
        # Capture only one immutable legal-net row; no stacked temporary
        # cube, validation pass over a synthetic trade cube, or second sum.
        net_values.append(np.frombuffer(raw.tobytes(), dtype=np.float32).reshape(raw.shape))
    rows = tuple(net_values)
    dates, paths = tuple(day.isoformat() for day in cube.dates), cube.path_ids
    depth = ({key: (1 if key in active_exposures else 0) for key in nets}
             if closeout_depth else None)
    format_mark = native_fixed_four if native_ties else None
    return ReportChunks(lambda: text_chunks(_report_lines(
        nets, ("",) * len(nets), rows, dates, paths,
        future_depth_by_id=depth, format_mark=format_mark)))


def render_ore_cube_reports(cube: DiscountedMarkCube,
                            assignments: NettingAssignments) -> tuple[str, str]:
    """Materialize ReportWriter rawcube/netcube for in-memory consumers."""
    raw, net = stream_ore_cube_reports(cube, assignments)
    return b"".join(raw.iter_bytes()).decode("utf-8"), b"".join(net.iter_bytes()).decode("utf-8")


def _serialized_lines(ids, dates, paths, values, scenario_generator_xml, closeout=None, *,
                      double_precision=False, paired_flows=None):
    precision = ".17g" if double_precision else ".9g"
    yield "\n".join((
        f"# asof       : {dates[0]}",
        f"# numIds     : {len(ids)}",
        f"# numDates   : {len(dates) - 1}",
        f"# samples    : {len(paths)}",
        f"# depth      : {4 if paired_flows is not None else 1 if closeout is None else 2}",
        f"# usesDblPrc : {str(double_precision).lower()}", "# dates      : ",
        *(f"# {day}" for day in dates[1:]),
        "# ids        : ", *(f"# {trade}" for trade in ids),
        f"# scenGenDta : {scenario_generator_xml}",
        f"# storeFlows : {str(paired_flows is not None).lower()}", "# storeCrSt  : 0", "#id,date,sample,depth,value",
    )) + "\n"
    for i in range(len(ids)):
        yield f"{i},0,0,0,{values[i, 0, 0]:{precision}}\n"
        for d in range(1, len(dates)):
            prefix = f"{i},{d},"
            for start in range(0, len(paths), _PATH_ROW_BLOCK):
                block = values[i, start:start + _PATH_ROW_BLOCK, d]
                if closeout is not None:
                    paired = closeout[i, start:start + _PATH_ROW_BLOCK, d]
                    nonzero = (block != 0) | (paired != 0)
                    flows = None
                    if paired_flows is not None:
                        flows = paired_flows[i, start:start + _PATH_ROW_BLOCK, d]
                        nonzero |= np.any(flows != 0, axis=1)
                    indices = np.flatnonzero(nonzero)
                    offsets = indices.tolist()
                    defaults, closeouts = block[indices].tolist(), paired[indices].tolist()
                    if flows is None:
                        for offset, default, paired_mark in zip(offsets, defaults, closeouts, strict=True):
                            lead = f"{prefix}{start + offset},"
                            if default != 0:
                                yield f"{lead}0,{default:.9g}\n"
                            if paired_mark != 0:
                                yield f"{lead}1,{paired_mark:.9g}\n"
                    else:
                        signed = flows[indices].tolist()
                        for offset, default, paired_mark, (positive, negative) in zip(
                                offsets, defaults, closeouts, signed, strict=True):
                            lead = f"{prefix}{start + offset},"
                            if default != 0:
                                yield f"{lead}0,{default:.9g}\n"
                            if paired_mark != 0:
                                yield f"{lead}1,{paired_mark:.9g}\n"
                            if positive != 0:
                                yield f"{lead}2,{positive:.9g}\n"
                            if negative != 0:
                                yield f"{lead}3,{negative:.9g}\n"
                    continue
                # Native sparse output omits both signs of zero, but always
                # publishes t0. flatnonzero preserves increasing path order.
                indices = np.flatnonzero(block)
                for offset, value in zip(indices.tolist(), block[indices].tolist(), strict=True):
                    yield f"{prefix}{start + offset},0,{value:{precision}}\n"


def stream_ore_serialized_cube(cube: DiscountedMarkCube, *,
                               scenario_generator_xml: str, closeout_raw_cube: TradeMarkCube | NativeRawCloseoutCube | None = None,
                               double_precision: bool = False,
                               paired_flow_depths: np.ndarray | None = None) -> ReportChunks:
    """Capture the native sparse default, optional raw closeout and signed flows."""
    values = _stored_matrix(cube, double_precision=double_precision)
    if double_precision and closeout_raw_cube is not None:
        raise ValueError("ORE double serialization does not support paired closeout marks")
    if (ET.fromstring(scenario_generator_xml).tag != "Simulation"
            or "\n" in scenario_generator_xml):
        raise ValueError("one source-resolved scenario generator XML line required")
    ids, dates, paths = cube.trade_ids, tuple(day.isoformat() for day in cube.dates), cube.path_ids
    closeout = None
    if closeout_raw_cube is not None:
        closeout = _paired_raw_marks(cube, closeout_raw_cube)
    if paired_flow_depths is not None and (
            closeout is None or paired_flow_depths.shape != (*values.shape, 2)
            or paired_flow_depths.dtype != np.float32 or paired_flow_depths.flags.writeable
            or not np.isfinite(paired_flow_depths).all() or np.any(paired_flow_depths[:, :, 0, :] != 0)
            or np.any(paired_flow_depths[..., 0] < 0) or np.any(paired_flow_depths[..., 1] > 0)):
        raise ValueError("paired ORE sparse flows must be immutable signed float32 on matching axes")
    return ReportChunks(lambda: text_chunks(_serialized_lines(
        ids, dates, paths, values, scenario_generator_xml, closeout, double_precision=double_precision,
        paired_flows=paired_flow_depths)))


def render_ore_serialized_cube(cube: DiscountedMarkCube, *, scenario_generator_xml: str) -> str:
    """Materialize the uncompressed native sparse cube for in-memory readers."""
    report = stream_ore_serialized_cube(cube, scenario_generator_xml=scenario_generator_xml)
    return b"".join(report.iter_bytes()).decode("utf-8")


__all__ = ["render_ore_cube_reports", "render_ore_serialized_cube",
           "stream_ore_cube_reports", "stream_ore_paired_raw_cube",
           "stream_ore_serialized_cube"]
