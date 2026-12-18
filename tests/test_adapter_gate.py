"""995m.3: requests on one adapter run together; another adapter waits its turn."""
import threading
import time

import pytest

from gaia_engine.adapter_gate import KEEP, AdapterGate


class Engine:
    def __init__(self):
        self.on, self.switches, self.running = None, [], 0

    def switch(self, want):
        assert self.running == 0, "switched while a request was running"
        self.switches.append(want)
        self.on = want


def _req(gate, eng, want, log, name, hold=0.0, started=None):
    with gate.use(want) as on:
        eng.running += 1
        log.append(("in", name, on))
        if started:
            started.set()
        time.sleep(hold)
        eng.running -= 1
    log.append(("out", name))


def _go(*args, **kw):
    t = threading.Thread(target=_req, args=args, kwargs=kw)
    t.start()
    return t


def test_requests_on_the_same_adapter_run_together():
    eng = Engine()
    gate = AdapterGate(None, eng.switch)
    log, a_in = [], threading.Event()
    t1 = _go(gate, eng, "a", log, "1", hold=0.3, started=a_in)
    a_in.wait()
    t2 = _go(gate, eng, "a", log, "2", hold=0.0)
    t2.join(timeout=0.2)
    assert not t2.is_alive(), "a second request on the same adapter waited"
    t1.join()
    assert eng.switches == ["a"]


def test_another_adapter_waits_until_the_running_ones_finish():
    eng = Engine()
    gate = AdapterGate("a", eng.switch)
    log, a_in = [], threading.Event()
    t1 = _go(gate, eng, "a", log, "a", hold=0.3, started=a_in)
    a_in.wait()
    t2 = _go(gate, eng, "b", log, "b")
    t1.join(); t2.join()
    assert log.index(("out", "a")) < log.index(("in", "b", "b"))
    assert eng.switches == ["b"]


def test_a_waiting_switch_holds_back_later_requests_on_the_old_adapter():
    eng = Engine()
    gate = AdapterGate("a", eng.switch)
    log, a_in = [], threading.Event()
    t1 = _go(gate, eng, "a", log, "a1", hold=0.3, started=a_in)
    a_in.wait()
    t2 = _go(gate, eng, "b", log, "b", hold=0.1)
    time.sleep(0.05)                       # b is queued before a2 comes
    t3 = _go(gate, eng, "a", log, "a2")
    for t in (t1, t2, t3):
        t.join()
    assert log.index(("out", "b")) < log.index(("in", "a2", "a")), "a2 jumped the queue"
    assert eng.switches == ["b", "a"]


def test_a_request_naming_no_adapter_runs_on_whatever_is_set():
    eng = Engine()
    gate = AdapterGate("a", eng.switch)
    with gate.use(KEEP) as on:
        assert on == "a"
    with gate.use(None) as on:             # None is the base model: a switch
        assert on is None
    assert eng.switches == [None]


def test_set_switches_for_later_requests_that_name_none():
    eng = Engine()
    gate = AdapterGate(None, eng.switch)
    gate.set("a")
    with gate.use() as on:
        assert on == "a"
    assert gate.active == "a"


def test_a_failed_switch_leaves_the_adapter_and_lets_others_in():
    calls = []

    def bad(want):
        calls.append(want)
        if want == "broken":
            raise RuntimeError("no such adapter file")
    gate = AdapterGate("a", bad)
    with pytest.raises(RuntimeError), gate.use("broken"):
        pass
    assert gate.active == "a"
    with gate.use("a") as on:              # not stuck behind the failed one
        assert on == "a"
