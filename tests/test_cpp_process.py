"""GPU gaia_cpp loads live in a child process; closing it ends the child (8xr4.28.7)."""
import os
import threading
import time

import pytest

from gaia_engine.cpp.process import CppProcessBackend

FAKE = "_fake_cpp_adapter:FakeAdapter"


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def cpp():
    b = CppProcessBackend(_factory=FAKE, model_path="/m/core.gguf", n_gpu_layers=99)
    yield b
    b.close()


def test_calls_run_in_the_child_and_close_ends_it(cpp):
    pid = cpp.health()["pid"]
    assert pid == cpp.pid and pid != os.getpid()
    assert cpp._backend.vram_mb() == 4321  # the manager's _cpp_vram_mb path
    cpp.close()
    time.sleep(0.2)
    assert not _alive(pid) and not cpp.alive
    with pytest.raises(RuntimeError, match="not running"):
        cpp.health()
    cpp.close()  # idempotent


def test_streaming_relays_chunks_to_write_fn(cpp):
    got = []
    cpp.stream_to_writer([{"role": "user", "content": "x"}], 3, write_fn=got.append)
    assert got == [b"data: 0 False\n\n", b"data: 1 False\n\n", b"data: 2 False\n\n", b"data: [DONE]\n\n"]
    got.clear()
    cpp.complete_to_writer("raw prompt", write_fn=got.append)
    assert got == [b"raw prompt"]


def test_continuity_is_per_calling_thread(cpp):
    msgs = [{"role": "user", "content": "hi"}]
    cpp.continuity_request(True)
    assert cpp.generate_json(msgs)["continuity"] is True
    got = []
    cpp.stream_to_writer(msgs, 1, write_fn=got.append)
    assert got[0] == b"data: 0 True\n\n"
    other = {}
    t = threading.Thread(target=lambda: other.update(cpp.generate_json(msgs)))
    t.start()
    t.join()
    assert other["continuity"] is False  # another thread never asked
    cpp.continuity_request(False)
    assert cpp.generate_json(msgs)["continuity"] is False


def test_health_is_not_queued_behind_a_generation(cpp):
    t = threading.Thread(target=cpp.slow, args=(1.5,))
    t.start()
    time.sleep(0.2)
    t0 = time.monotonic()
    assert cpp.health()["status"] == "ok"
    assert time.monotonic() - t0 < 0.5
    t.join()


def test_attributes_and_adapters(cpp):
    assert cpp._lora_path is None
    assert cpp.load_adapter("/a.gguf", 1.0) is True
    assert cpp._lora_path == "/a.gguf"


def test_errors_are_raised_and_the_child_keeps_serving(cpp):
    with pytest.raises(RuntimeError, match="ValueError: bad"):
        cpp.boom()
    assert cpp.health()["status"] == "ok"


def test_write_fn_failure_raises_after_draining(cpp):
    def broken(_):
        raise BrokenPipeError("client went away")
    with pytest.raises(BrokenPipeError):
        cpp.stream_to_writer([{"role": "user", "content": "x"}], 3, write_fn=broken)
    assert cpp.health()["status"] == "ok"


def test_child_crash_is_reported(cpp):
    with pytest.raises(RuntimeError, match="died"):
        cpp.crash()
    time.sleep(0.2)
    assert not cpp.alive


def test_load_failure_raises_and_leaves_no_child():
    with pytest.raises(RuntimeError, match="cannot load /m/x"):
        CppProcessBackend(_factory=FAKE, model_path="/m/x", fail=True)
