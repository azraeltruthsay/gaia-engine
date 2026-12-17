"""y9t1: each generation's decode speed is kept, so a slowed decode path
(7iwd: 13.8 tok/s for weeks instead of 41) can be noticed."""
from types import SimpleNamespace

from gaia_engine import core, manager


def _engine():
    e = core.GAIAEngine.__new__(core.GAIAEngine)
    e.device, e._active_adapter = "cuda", "prime_thinking_v3"
    return e


def test_kept_with_what_shapes_it():
    e = _engine()
    e._note_speed(3300, 80.0, 2500, SimpleNamespace(max_len=8192), "stream")
    e._note_speed(0, 1.0, 10, None, "stream")       # nothing generated: nothing to say
    (r,) = e.speed()["recent"]
    assert r["tok_s"] == 41.2 and r["tokens"] == 3300 and r["prompt_tokens"] == 2500
    assert r["device"] == "cuda" and r["adapter"] == "prime_thinking_v3" and r["static_kv"] == 8192


def test_only_the_recent_ones():
    e = _engine()
    for i in range(core.SPEED_KEEP + 5):
        e._note_speed(100, 1.0, 10, None, "generate")
    assert len(e.speed()["recent"]) == core.SPEED_KEEP


def test_manager_answers_from_the_last_copy_while_busy():
    m = manager.EngineManager.__new__(manager.EngineManager)
    m.worker_port = 1234
    m._active_inference_count = 0
    m.proxy_to_worker = lambda method, path, headers: (200, {}, b'{"recent": [{"tok_s": 40.0}]}')
    assert m.speed_response()["recent"] == [{"tok_s": 40.0}]
    m._active_inference_count = 1
    m.proxy_to_worker = lambda *a: (_ for _ in ()).throw(AssertionError("must not ask the busy worker"))
    got = m.speed_response()
    assert got["recent"] == [{"tok_s": 40.0}] and got["source"] == "manager"
    m.worker_port = None
    assert m.speed_response() == {"recent": [], "source": "manager"}
