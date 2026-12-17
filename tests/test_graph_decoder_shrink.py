"""xani: the CUDA-graph static KV grows for a long prompt and shrinks back
after a few short ones (it only grew; Prime fell from 47 to 14 t/s)."""
import types

import pytest

from gaia_engine import core


class _FakeDecoder:
    def __init__(self, model, max_len, device, limit=0):
        self.model, self.max_len, self.failed, self.limit = model, max_len, set(), max(limit, max_len)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(core, "GRAPH_DECODE_ENABLED", True)
    monkeypatch.setattr(core, "_GraphDecoder", _FakeDecoder)
    monkeypatch.setattr(core, "_static_kv_bytes_per_token", lambda cfg: 1)
    monkeypatch.setattr(core.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(core.torch.cuda, "mem_get_info", lambda: (10 ** 12, 10 ** 12))
    model_type = next(iter(core._GRAPH_VERIFIED_MODEL_TYPES))
    model = types.SimpleNamespace(config=types.SimpleNamespace(
        model_type=model_type, get_text_config=lambda: None), device="cuda")
    e = core.GAIAEngine.__new__(core.GAIAEngine)
    e.device, e.model = "cuda", model
    return e


def test_grows_then_shrinks_after_short_requests(engine):
    assert engine._graph_decoder_for(9000).max_len == 16384
    for _ in range(core._GRAPH_SHRINK_AFTER - 1):
        assert engine._graph_decoder_for(1000).max_len == 16384
    assert engine._graph_decoder_for(1000).max_len == core._GRAPH_MIN_LEN


def test_a_mid_sized_request_keeps_it(engine):
    engine._graph_decoder_for(9000)
    for _ in range(5):
        assert engine._graph_decoder_for(6000).max_len == 16384


def test_starts_at_the_prompt_and_may_grow_to_the_reply(engine):
    """7iwd: sized for the longest reply up front, every step attended over
    16K slots: 13.8 t/s against 41 for the same 3300 tokens."""
    gd = engine._graph_decoder_for(2500 + 9216 + 1, start_len=2500 + core._GRAPH_START_AHEAD)
    assert gd.max_len == 4096 and gd.limit == 16384


def test_sized_for_the_whole_reply_when_growing_would_not_fit(engine, monkeypatch):
    # room for a 16K buffer, but not for the 8K one and the 16K one at once
    monkeypatch.setattr(core.torch.cuda, "mem_get_info", lambda: ((16384 + core._GRAPH_VRAM_MARGIN_MB + 100) * 2 ** 20, 0))
    monkeypatch.setattr(core, "_static_kv_bytes_per_token", lambda cfg: 2 ** 20)
    gd = engine._graph_decoder_for(12000, start_len=3000)
    assert gd.max_len == 16384 == gd.limit


def test_a_reused_decoder_takes_the_new_limit(engine):
    engine._graph_decoder_for(3000, start_len=3000)
    gd = engine._graph_decoder_for(12000, start_len=3000)
    assert gd.max_len == 4096 and gd.limit == 16384


def test_a_request_that_can_grow_starts_small_after_a_long_one(engine):
    """dpsl: a buffer grown to 16K by one reply was reused at 16K by the
    next (14 t/s against 32 at 4K)."""
    engine._graph_decoder_for(3000 + 9216, start_len=16000)
    assert engine._graph_decoder.max_len == 16384
    gd = engine._graph_decoder_for(3000 + 9216, start_len=3000)
    assert gd.max_len == 4096 and gd.limit == 16384
    assert engine._graph_decoder_for(3000 + 9216, start_len=3000) is gd
