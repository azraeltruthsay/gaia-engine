"""yj81.1: releasing Core's CPU copy re-read 1934 tokens before saving its
state (14.7 s), inside a wake that waited on it. On the CPU, when the live KV
holds another request, the text is kept and no KV is saved; a state that
doesn't match it is removed so it's never restored."""
import threading

from gaia_engine.cpp.backend import GaiaCppBackendAdapter


class _Native:
    def __init__(self):
        self.reads = []

    def generate(self, text, *a):
        self.reads.append(text)

        class R:
            prompt_tokens, reused_tokens = 10, 0
        return R()


def _adapter(tmp_path, monkeypatch, gpu_layers, last, context):
    monkeypatch.setenv("GAIA_CPP_CONTINUITY_DIR", str(tmp_path))
    monkeypatch.delenv("GAIA_CPP_CONTINUITY_REREAD_CPU", raising=False)
    a = object.__new__(GaiaCppBackendAdapter)
    a.model_path, a.n_gpu_layers, a._kv_control = str(tmp_path / "m.gguf"), gpu_layers, True
    a._request_lock, a._backend = threading.Lock(), _Native()
    a._last_prompt, a._context_prompt, a._lora_set = last, context, []
    a.save_kv = lambda path: (open(path, "w").write("kv"), 10)[1]
    return a


def test_cpu_with_another_request_in_the_kv_keeps_only_the_text(tmp_path, monkeypatch):
    a = _adapter(tmp_path, monkeypatch, 0, last="an audit prompt", context="her turn")
    (tmp_path / "m.kvstate").write_text("old")
    r = a.save_continuity()
    assert r["reason"] == "text_only" and a._backend.reads == []
    assert (tmp_path / "m.prompt.txt").read_text() == "her turn"
    assert not (tmp_path / "m.kvstate").exists()


def test_cpu_when_the_kv_holds_her_turn_saves_as_before(tmp_path, monkeypatch):
    a = _adapter(tmp_path, monkeypatch, 0, last="her turn", context="her turn")
    assert a.save_continuity()["ok"] and a._backend.reads == ["her turn"]
    assert (tmp_path / "m.kvstate").exists()


def test_gpu_still_re_reads(tmp_path, monkeypatch):
    a = _adapter(tmp_path, monkeypatch, 99, last="an audit prompt", context="her turn")
    assert a.save_continuity()["ok"] and a._backend.reads == ["her turn"]


def test_the_old_behaviour_is_a_switch_away(tmp_path, monkeypatch):
    a = _adapter(tmp_path, monkeypatch, 0, last="an audit prompt", context="her turn")
    monkeypatch.setenv("GAIA_CPP_CONTINUITY_REREAD_CPU", "1")
    assert a.save_continuity()["ok"] and a._backend.reads == ["her turn"]
