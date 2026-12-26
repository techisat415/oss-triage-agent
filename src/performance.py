"""Per-operation diagnostics. Durations overlap when stages run concurrently."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import wraps
from threading import Lock
from time import monotonic

_current = ContextVar("trace", default=None)


class Workers(ThreadPoolExecutor):
    def submit(self, fn, /, *args, **kwargs):
        return super().submit(copy_context().run, fn, *args, **kwargs)


class Trace:
    def __init__(self):
        self.start = monotonic()
        self.lock = Lock()
        self.ms = {}
        self.calls = {}
        self.active = []

    def snapshot(self):
        with self.lock:
            return dict(
                elapsed_ms=round((monotonic() - self.start) * 1000, 2),
                stage_ms=dict(self.ms),
                calls=dict(self.calls),
                active=list(self.active),
            )


@contextmanager
def tracing(trace=None):
    trace = trace or Trace()
    token = _current.set(trace)
    try:
        yield trace
    finally:
        _current.reset(token)


def count(key, n=1):
    t = _current.get()
    if t:
        with t.lock:
            t.calls[key] = t.calls.get(key, 0) + n


@contextmanager
def stage(name):
    t = _current.get()
    if not t:
        yield
        return
    with t.lock:
        t.active.append(name)
    start = monotonic()
    try:
        yield
    finally:
        with t.lock:
            t.active.remove(name)
            t.ms[name] = round(t.ms.get(name, 0) + (monotonic() - start) * 1000, 2)


def measured(name):
    def decorate(fn):
        @wraps(fn)
        def run(*a, **kw):
            with stage(name):
                return fn(*a, **kw)

        return run

    return decorate


def report(fn):
    @wraps(fn)
    def run(*a, **kw):
        with tracing(_current.get()) as t:
            result = fn(*a, **kw)
            d = result if isinstance(result, dict) else result.diagnostics
            d["performance"] = t.snapshot()
            return result

    return run


_pending = {}
_guard = Lock()


def singleflight(key, fn):
    with _guard:
        leader = key not in _pending
        future = _pending.setdefault(key, Future())
    if not leader:
        return future.result(timeout=50)
    try:
        value = fn()
        future.set_result(value)
        return value
    except BaseException as exc:
        future.set_exception(exc)
        raise
    finally:
        with _guard:
            _pending.pop(key, None)
