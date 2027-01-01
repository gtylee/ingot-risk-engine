"""Future rows of the paired raw report, in trade/date/sample/depth order."""
from itertools import repeat

import numpy as np

from ingot.reports.chunks import text_chunks
from ingot.reports.formatting import block_writer


def paired_blocks(prefixes, dates, paths, values, closeout, future_cashflow_depths, format_mark, block_size):
    sample_prefixes = tuple(f"{path + 1}," for path in paths)
    # Wider or non-native inputs retain the Python precision policy.
    signed = (format_mark is not None and future_cashflow_depths is not None
              and values.dtype == closeout.dtype == future_cashflow_depths.dtype == np.float32)
    writer = block_writer() if signed else None
    samples = tuple(p.encode("ascii") for p in sample_prefixes) if writer else ()

    def rows():
        formatter = format_mark or (lambda value: f"{value:.4f}")
        for i, prefix in enumerate(prefixes):
            for d, day in enumerate(dates[1:], 1):
                dated_prefix = f"{prefix}{d},{day},"
                for start in range(0, len(paths), block_size):
                    stop = min(start + block_size, len(paths))
                    if writer is not None:
                        block = np.empty((stop - start, 4), dtype=np.float32)
                        block[:, 0] = values[i, start:stop, d]
                        block[:, 1] = closeout[i, start:stop, d]
                        block[:, 2:] = future_cashflow_depths[i, start:stop, d - 1]
                        yield writer.signed_cube(block, dated_prefix.encode(), samples[start:stop])
                        continue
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

    yield from rows() if writer else text_chunks(rows())


def cube_chunks(method, rows, *args, **kwargs):
    """Keep Python header and t0 rows. Older ABI-1 wheels lack these optional methods."""
    writer = getattr(block_writer(), method, None) if method else None
    lines = rows(*args, **kwargs, writer=writer)
    if writer is None:
        yield from text_chunks(lines)
    else:
        for part in lines:
            yield part.encode() if isinstance(part, str) else part


def sparse_block(writer, prefix, samples, values, closeout, flows, i, start, d):
    stop = start + len(values)
    depths = 4 if flows is not None else 2 if closeout is not None else 1
    block = np.empty((len(values), depths), dtype=np.float32)
    block[:, 0] = values
    if closeout is not None:
        block[:, 1] = closeout[i, start:stop, d]
    if flows is not None:
        block[:, 2:] = flows[i, start:stop, d]
    return writer(block, prefix.encode(), samples[start:stop])
