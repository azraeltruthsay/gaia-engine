"""7iwd: the static KV doubles during a reply, keeping what's written: a
tiny model decodes the same tokens whether its buffer grew or not."""
import pytest
import torch

from gaia_engine import core

transformers = pytest.importorskip("transformers")


def _tiny():
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                   max_position_embeddings=512)
    torch.manual_seed(0)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def _greedy(model, max_len, limit, steps):
    gd = core._GraphDecoder(model, max_len, "cpu", limit=limit)
    gd.graphs, gd.failed = {}, {("k", False)}        # eager steps on the static cache (no CUDA here)
    ids = torch.tensor([[1, 5, 9, 3, 7]])
    with torch.no_grad():
        logits = gd.prefill(ids)
        out = []
        for _ in range(steps):
            nxt = logits.argmax(-1)
            out.append(int(nxt))
            logits, _ = gd.step(nxt, ("k", False))
    return out, gd


def test_growing_keeps_the_reply_the_same(monkeypatch):
    monkeypatch.setattr(core.torch.cuda, "empty_cache", lambda: None)
    model = _tiny()
    fixed, _ = _greedy(model, 64, 64, 40)
    grown, gd = _greedy(model, 8, 64, 40)
    assert gd.max_len == 64 and grown == fixed


def test_full_at_the_limit(monkeypatch):
    monkeypatch.setattr(core.torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(RuntimeError, match="full"):
        _greedy(_tiny(), 8, 16, 20)
