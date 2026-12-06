"""d3px: the torch engine's /hidden/read matches gaia_cpp's: the last prompt
token's hidden state of chosen layers, layer i = output of block i."""
import threading
import types

import pytest

torch = pytest.importorskip("torch")
core = pytest.importorskip("gaia_engine.core")


class FakeModel:
    device = "cpu"

    def __call__(self, ids, use_cache, output_hidden_states):
        n = ids.shape[1]
        # embeddings + 12 blocks; block i's output is filled with i+1
        hs = tuple(torch.full((1, n, 3), float(i)) for i in range(13))
        return types.SimpleNamespace(hidden_states=hs)


class FakeTok:
    def encode(self, text, return_tensors=None):
        return torch.zeros((1, len(text.split())), dtype=torch.long)


def _engine():
    e = object.__new__(core.GAIAEngine)
    e._lock = threading.Lock()
    e.device = "cpu"
    e.model = FakeModel()
    e.tokenizer = FakeTok()
    e.formatter = types.SimpleNamespace(format_conversation=lambda m, enable_thinking=True: "a b c d")
    return e


def test_reads_block_outputs_for_the_asked_layers():
    got = _engine().read_hidden([{"role": "user", "content": "hi"}], [0, 4])
    assert got["layers"][0] == [1.0, 1.0, 1.0] and got["layers"][4] == [5.0, 5.0, 5.0]
    assert got["prompt_tokens"] == 4 and got["n_embd"] == 3


def test_default_layers_every_fourth_and_the_last_and_bad_layers_refused():
    assert list(_engine().read_hidden([{"role": "user", "content": "hi"}])["layers"]) == [0, 4, 8, 11]
    with pytest.raises(ValueError):
        _engine().read_hidden([{"role": "user", "content": "hi"}], [12])
    with pytest.raises(ValueError):
        _engine().read_hidden([{"role": "user", "content": [{"type": "image"}]}])
