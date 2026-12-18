"""One LoRA adapter at a time, shared fairly by requests that run together.

gaia_cpp applies an adapter to the whole context, so every request decoded
in a batch answers with the same adapter. Before this, the adapter was one
global setting: a client that changed it changed it for everyone, and the
next request of another client ran on the wrong one (995m.3: a test's
/adapter/set null took CodeMind's adapter away for ~10 s, 2026-12-17).

A request may now name the adapter it needs. Requests on the same adapter
run together; one that needs another waits until those finish, and then the
adapter is switched. Requests are let in in arrival order: a request that
needs a switch holds back the ones that came after it, so a stream of
requests on one adapter can't keep another waiting forever. A request that
names none (KEEP) runs on whatever is set, as before.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import contextmanager

KEEP = object()   # no adapter named: run on whatever is set


class AdapterGate:
    def __init__(self, current: str | None, switch: Callable[[str | None], None]):
        """`current`: the adapter set now (a path, or None for the base model).
        `switch(want)`: sets it; called only while no request is running."""
        self._on = current
        self._switch = switch
        self._running = 0
        self._queue: list = []      # waiting requests, in arrival order: [ticket, want]
        self._cv = threading.Condition()

    @property
    def active(self) -> str | None:
        return self._on

    def _wants(self, want) -> str | None:
        return self._on if want is KEEP else want

    def _may_enter(self, ticket) -> bool:
        for t, want in self._queue:
            if t is ticket:
                return self._wants(want) == self._on or self._running == 0
            if self._wants(want) != self._on:
                return False        # someone ahead needs a switch: wait behind them
        return False

    @contextmanager
    def use(self, want=KEEP):
        """Run one request with `want` set (KEEP: whatever is set)."""
        ticket = object()
        with self._cv:
            self._queue.append([ticket, want])
            try:
                while not self._may_enter(ticket):
                    self._cv.wait()
                if self._wants(want) != self._on:   # nothing is running: switch now
                    self._switch(want)
                    self._on = want
            finally:
                self._queue = [q for q in self._queue if q[0] is not ticket]
                self._cv.notify_all()
            self._running += 1
        try:
            yield self._on
        finally:
            with self._cv:
                self._running -= 1
                self._cv.notify_all()

    def set(self, want: str | None) -> None:
        """Set the adapter for requests that name none (/adapter/set): waits
        its turn like a request, and switches when it is let in."""
        with self.use(want):
            pass
