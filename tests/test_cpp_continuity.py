"""gqqd: continuity on gaia_cpp.

The orchestrator's clutch asks /cache/export_context for the context to
replay into the other gear's model; gaia_cpp answered "path not found", so
every gear shift since Core moved to gaia_cpp started cold. And nothing saved
gaia_cpp's KV, so Core's never survived a restart or sleep. Now the adapter
remembers the last text prompt, exports it, and saves/restores its KV per
model file on release/load.
"""

import json
import os
import threading

import pytest

backend = pytest.importorskip("gaia_engine.cpp.backend")
from gaia_engine.manager import EngineManager  # noqa: E402


class FakeKv:
    def __init__(self, tokens=300):
        self.tokens = tokens
        self.saved = []
        self.loaded = []

    def kv_stats(self):
        return {"prefix_reuse": True, "cached_tokens": self.tokens, "snapshot_slots": 2}

    def save_state(self, path):
        with open(path, "wb") as f:
            f.write(b"kv")
        self.saved.append(path)
        return self.tokens

    def load_state(self, path):
        self.loaded.append(path)
        return self.tokens


def _adapter(model_path="", fake=None):
    a = object.__new__(backend.GaiaCppBackendAdapter)
    a._backend = fake or FakeKv()
    a._request_lock = threading.Lock()
    a._kv_control = True
    a._kv_last = {}
    a._last_prompt = ""
    a._context_prompt = ""
    a.model_path = model_path
    return a


@pytest.fixture
def cdir(tmp_path, monkeypatch):
    d = tmp_path / "continuity"
    monkeypatch.setenv("GAIA_CPP_CONTINUITY_DIR", str(d))
    monkeypatch.delenv("GAIA_CPP_CONTINUITY", raising=False)
    return d


def test_text_prompts_are_remembered_media_prompts_are_not():
    a = _adapter()
    a._render_prompt = lambda messages, enable_thinking=True, media=None: "<turn>" + messages[0]["content"]
    a._build_prompt([{"role": "user", "content": "hello"}])
    assert a._last_prompt == "<turn>hello"
    a._build_prompt([{"role": "user", "content": "look"}], media=[b"img"])
    assert a._last_prompt == "<turn>hello"


def test_export_context_has_the_torch_engine_shape():
    a = _adapter()
    a._last_prompt = "system...user: hi"
    out = a.export_context()
    assert out["ok"] and out["prefix_text"] == "system...user: hi"
    assert out["source"] == "gaia_cpp:last_prompt"
    assert out["prefix_tokens"] == 300 and out["segments"] == {}
    assert _adapter().export_context()["ok"] is False      # nothing held yet


def test_save_then_restore_round_trip(tmp_path, cdir):
    model = tmp_path / "Gemma4-12B-Q6_K.gguf"
    model.write_bytes(b"m")
    a = _adapter(str(model))
    a._last_prompt = "what she was holding"
    saved = a.save_continuity()
    assert saved["ok"] and saved["tokens"] == 300
    assert (cdir / "Gemma4-12B-Q6_K.prompt.txt").read_text() == "what she was holding"

    b = _adapter(str(model))
    restored = b.restore_continuity()
    assert restored["ok"] and b.export_context()["prefix_text"] == "what she was holding"
    assert b._backend.loaded == [str(cdir / "Gemma4-12B-Q6_K.kvstate")]


def test_state_is_keyed_by_the_real_model_file(tmp_path, cdir):
    """core.gguf is a symlink: a new bake behind it must not load the old KV,
    and the GPU and CPU files keep separate states."""
    old = tmp_path / "Core-v2-Q4_K_M.gguf"
    old.write_bytes(b"m")
    link = tmp_path / "core.gguf"
    os.symlink(old, link)
    a = _adapter(str(link))
    a._last_prompt = "x"
    assert a.save_continuity()["path"].endswith("Core-v2-Q4_K_M")
    new = tmp_path / "Core-v3-Q4_K_M.gguf"
    new.write_bytes(b"m")
    os.remove(link)
    os.symlink(new, link)
    b = _adapter(str(link))
    assert b.restore_continuity()["ok"] is False and b._backend.loaded == []


def test_switched_off_or_no_model(tmp_path, cdir, monkeypatch):
    assert _adapter("").save_continuity()["ok"] is False
    monkeypatch.setenv("GAIA_CPP_CONTINUITY", "0")
    model = tmp_path / "m.gguf"
    model.write_bytes(b"m")
    assert _adapter(str(model)).save_continuity() == {"ok": False, "reason": "disabled"}


def test_manager_serves_export_context():
    m = EngineManager.__new__(EngineManager)
    m._op_lock = threading.RLock()
    m._loading = None
    m._adapter_paths = {}
    a = _adapter()
    a._last_prompt = "carry me"
    status, _, out = m._proxy_cpp("POST", "/cache/export_context", b"{}", a)
    assert status == 200 and json.loads(out)["prefix_text"] == "carry me"


def test_manager_saves_continuity_on_release(tmp_path, cdir):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"m")
    a = _adapter(str(model))
    a._last_prompt = "held"
    m = EngineManager.__new__(EngineManager)
    m._lock = threading.Lock()
    m._cpp_backend = a
    m.model_path = str(model)
    m.worker_process = None
    m.worker_port = None
    m.device = "cpu"
    m.backend = "cpp"
    out = m.stop_worker()
    assert out["ok"] and (cdir / "m.kvstate").exists() and (cdir / "m.prompt.txt").exists()


def test_the_conversation_turn_wins_over_internal_checks():
    """The prompt carried is the conversation's turn (marked continuity),
    not whichever internal check ran last."""
    a = _adapter()
    a._render_prompt = lambda messages, enable_thinking=True, media=None: messages[0]["content"]
    a.continuity_request(True)
    a._build_prompt([{"role": "user", "content": "the conversation"}])
    a.continuity_request(False)
    a._build_prompt([{"role": "user", "content": "pre-send check"}])
    out = a.export_context()
    assert out["prefix_text"] == "the conversation" and out["source"] == "gaia_cpp:conversation"


def test_the_flag_is_per_thread():
    a = _adapter()
    a._render_prompt = lambda messages, enable_thinking=True, media=None: messages[0]["content"]
    a.continuity_request(True)
    t = threading.Thread(target=lambda: a._build_prompt([{"role": "user", "content": "other thread"}]))
    t.start()
    t.join()
    assert a._context_prompt == ""


def test_release_doesnt_wait_on_a_running_generation(tmp_path, cdir):
    """yj81.1: a gear shift waited 79 s for a background audit so the release
    could save a KV that carried nothing. Now it releases at once."""
    import time
    model = tmp_path / "m.gguf"
    model.write_bytes(b"m")
    a = _adapter(str(model))
    a._last_prompt = "held"
    m = EngineManager.__new__(EngineManager)
    m._lock = threading.Lock()
    m._cpp_backend = a
    m.model_path = str(model)
    m.worker_process = None
    m.worker_port = None
    m.device = "cpu"
    m.backend = "cpp"
    a._request_lock.acquire()   # a generation is running
    try:
        assert a.generating()
        t0 = time.time()
        out = m.stop_worker()
        assert out["ok"] and time.time() - t0 < 1.0
        assert not (cdir / "m.kvstate").exists()
    finally:
        a._request_lock.release()


def test_generating_counts_slots():
    a = _adapter()
    a.slots = 3
    a._inflight = 0
    assert not a.generating()
    a._inflight = 2
    assert a.generating()


class KvHolding(FakeKv):
    """A cache that holds one prompt: the last one read."""

    def __init__(self):
        super().__init__()
        self.holds = ""
        self.saved_holding = []

    def generate(self, prompt, max_tokens, *a):
        from types import SimpleNamespace
        reused = len(prompt) if prompt == self.holds else 0
        self.holds = prompt
        return SimpleNamespace(prompt_tokens=len(prompt), reused_tokens=reused)

    def save_state(self, path):
        self.saved_holding.append(self.holds)
        return super().save_state(path)


def test_the_kv_saved_is_the_text_saved(tmp_path, cdir):
    """h87e bug 8: her turn's prompt was saved as the text, and the live KV,
    which held the internal check that ran after it, as the cache."""
    model = tmp_path / "m.gguf"
    model.write_bytes(b"m")
    kv = KvHolding()
    a = _adapter(str(model), kv)
    a.n_gpu_layers = 99   # yj81.1: on the CPU the re-read is skipped (test_cpp_continuity_cpu_skip_yj81)
    a._render_prompt = lambda messages, enable_thinking=True, media=None: messages[0]["content"]
    a.continuity_request(True)
    a._build_prompt([{"role": "user", "content": "the conversation"}])
    kv.holds = "the conversation"
    a.continuity_request(False)
    a._build_prompt([{"role": "user", "content": "pre-send check"}])
    kv.holds = "pre-send check"                  # the check ran last
    assert a.save_continuity()["ok"]
    assert kv.saved_holding == ["the conversation"]
    assert (cdir / "m.prompt.txt").read_text() == "the conversation"


def test_a_failed_re_read_still_saves(tmp_path, cdir):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"m")
    a = _adapter(str(model))                     # FakeKv has no generate
    a._last_prompt = "what she was holding"
    assert a.save_continuity()["ok"]


class KvWithLora(FakeKv):
    def load_lora(self, path, scale):
        self.loaded.clear()          # an adapter change empties the cache
        return True

    def clear_lora(self):
        self.loaded.clear()


def _model(tmp_path):
    m = tmp_path / "m.gguf"
    m.write_bytes(b"m")
    (tmp_path / "standing.gguf").write_bytes(b"a")
    return str(m), str(tmp_path / "standing.gguf")


def test_a_state_saved_under_an_adapter_waits_for_it(tmp_path, cdir):
    """h87e bug 7: KV computed under an adapter is wrong without it, and a
    standing adapter loaded after the model wiped a restored state."""
    model, standing = _model(tmp_path)
    a = _adapter(model, KvWithLora())
    a._last_prompt = "her turn"
    a.load_adapter(standing, 0.5)
    assert a.save_continuity()["ok"]

    b = _adapter(model, KvWithLora())
    out = b.restore_continuity()
    assert not out["ok"] and out["reason"] == "adapters differ"
    assert b._backend.loaded == [] and b.export_context()["prefix_text"] == "her turn"
    b.load_adapter(standing, 0.5)                       # the standing adapter arrives
    assert b._backend.loaded == [str(cdir / "m.kvstate")]


def test_another_scale_is_another_set(tmp_path, cdir):
    model, standing = _model(tmp_path)
    a = _adapter(model, KvWithLora())
    a._last_prompt = "her turn"
    a.load_adapter(standing, 0.5)
    a.save_continuity()
    b = _adapter(model, KvWithLora())
    b.restore_continuity()
    b.load_adapter(standing, 1.0)
    assert b._backend.loaded == []


def test_a_state_saved_before_adapters_were_recorded_still_restores(tmp_path, cdir):
    model, _ = _model(tmp_path)
    a = _adapter(model, KvWithLora())
    a._last_prompt = "her turn"
    a.save_continuity()
    (cdir / "m.adapters.json").unlink()
    b = _adapter(model, KvWithLora())
    assert b.restore_continuity()["ok"] and b._backend.loaded == [str(cdir / "m.kvstate")]


# yj81: an opt-in prompt trace, to see where a turn's prompt stops matching
# the cache. Off unless <trace dir>/ON exists. (The model path is not a
# link: the trace names the file after the real model, and with /models
# mounted /models/core-gpu.gguf resolves to another name.)
import types  # noqa: E402

R = types.SimpleNamespace(prompt_tokens=900, reused_tokens=512, evaluated_tokens=388,
                          snapshot_restored=False, aborted=False, completion_tokens=3)


@pytest.fixture
def tdir(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_CPP_CONTINUITY_DIR", str(tmp_path / "continuity"))
    monkeypatch.delenv("GAIA_CPP_TRACE_DIR", raising=False)
    return tmp_path / "trace"


def test_nothing_is_written_without_the_flag(tdir):
    a = _adapter("/no-such-dir/core-gpu.gguf")
    a._log_reuse(R, "<|turn>system ...")
    assert not tdir.exists()


def test_with_the_flag_each_request_is_written(tdir):
    tdir.mkdir()
    (tdir / "ON").write_text("")
    a = _adapter("/no-such-dir/core-gpu.gguf")
    a._log_reuse(R, "first prompt")
    a._log_reuse(R, "second prompt")
    rows = [json.loads(line) for line in (tdir / "core-gpu.jsonl").read_text().splitlines()]
    assert [r["prompt"] for r in rows] == ["first prompt", "second prompt"]
    assert rows[0]["reused"] == 512 and rows[0]["evaluated"] == 388


def test_the_trace_says_where_the_time_went(tdir):
    tdir.mkdir()
    (tdir / "ON").write_text("")
    a = _adapter("/no-such-dir/core-gpu.gguf")
    got = []

    def fake_stream(prompt, cb, n):
        import time as _t
        _t.sleep(0.05)
        cb("hi")
        _t.sleep(0.05)
        return R
    res = a._call(fake_stream, 1.0, "p", got.append, 4)
    a._log_reuse(res, "p")
    row = json.loads((tdir / "core-gpu.jsonl").read_text().splitlines()[0])
    assert got == ["hi"]
    assert 0.04 <= row["first_token_s"] < row["elapsed_s"]
    assert row["elapsed_s"] >= 0.09 and row["completion_tokens"] == 3
    assert row["prompt"] == "p"


def test_a_call_with_no_callback_has_no_first_token(tdir):
    tdir.mkdir()
    (tdir / "ON").write_text("")
    a = _adapter("/no-such-dir/core-gpu.gguf")
    a._log_reuse(a._call(lambda p, n: R, 1.0, "p", 4), "p")
    row = json.loads((tdir / "core-gpu.jsonl").read_text().splitlines()[0])
    assert "first_token_s" not in row and row["elapsed_s"] >= 0


def test_a_first_token_sent_from_another_thread_is_seen(tdir):
    import threading as _th
    tdir.mkdir()
    (tdir / "ON").write_text("")
    a = _adapter("/no-such-dir/core-gpu.gguf")

    def native_like(prompt, cb, n):
        w = _th.Thread(target=cb, args=("hi",))
        w.start()
        w.join()
        return R
    a._log_reuse(a._call(native_like, 1.0, "p", lambda d: None, 4), "p")
    row = json.loads((tdir / "core-gpu.jsonl").read_text().splitlines()[0])
    assert row["first_token_s"] is not None
