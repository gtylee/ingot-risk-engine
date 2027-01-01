"""Resolve the optional numeric block writer once per staged generation."""
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
import os


_PENDING = object()
_STANDALONE = object()
_writer = ContextVar("ingot_report_writer", default=_STANDALONE)


@contextmanager
def formatting_job():
    """A nested or subsequent generation gets its own lazy selection."""
    token = _writer.set(_PENDING)
    try:
        yield
    finally:
        _writer.reset(token)


def block_writer():
    """Return None for Python. Runtime conversion errors always propagate."""
    writer = _writer.get()
    if writer is _STANDALONE:
        return _select()
    if writer is _PENDING:
        writer = _select()
        _writer.set(writer)
    return writer


def _select():
    mode = os.environ.get("INGOT_REPORT_FORMATTER", "auto")
    if mode == "python":
        return None
    if mode not in ("auto", "native"):
        raise ValueError("INGOT_REPORT_FORMATTER must be auto, python or native")
    try:
        module = import_module("ingot_report_native")
        if (getattr(module, "FORMAT_ABI", None) != 1
                or not callable(getattr(module, "scenario", None))
                or not callable(getattr(module, "signed_cube", None))):
            raise ImportError("incompatible ingot-report-native format ABI")
    except (ImportError, OSError) as exc:
        if mode == "native":
            raise ValueError("native report formatter unavailable or incompatible") from exc
        return None
    return module
