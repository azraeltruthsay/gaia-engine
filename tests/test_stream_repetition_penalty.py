"""The stream path gets the repetition penalty generate() has had since 0xw:
a practice answer looped on one regex fragment ~100 times without it."""
import torch

from gaia_engine.core import (_apply_repetition_penalty, _repetition_penalty,
                              _slide_repetition_window)
from test_stop_strings import _engine

A, B, EOS = 0, 1, 2


class _Out:
    def __init__(self, logits):
        self.logits, self.past_key_values = logits, None


class LoopModel:
    """Always prefers A a little over B; EOS after six tokens."""
    device = "cpu"

    def __init__(self):
        self.calls = 0

    def __call__(self, ids, **_):
        self.calls += 1
        logits = torch.zeros(1, 1, 3)
        logits[0, -1, A], logits[0, -1, B] = 1.0, 0.95
        if self.calls > 6:
            logits[0, -1, EOS] = 9.0
        return _Out(logits)


class ABTokenizer:
    def encode(self, text, return_tensors=None, add_special_tokens=True):
        return torch.zeros(1, 3, dtype=torch.long) if return_tensors else []

    def decode(self, ids, skip_special_tokens=True):
        return "".join("ab"[i] for i in ids if i < 2)


def _stream(**kw):
    eng = _engine()
    eng.model, eng.tokenizer = LoopModel(), ABTokenizer()
    eng.formatter.stop_token_ids, eng.formatter.eos_token_id = {EOS}, EOS
    chunks = list(eng.generate_stream([{"role": "user", "content": "hi"}], max_tokens=20,
                                      temperature=0, **kw))
    return "".join(c["choices"][0].get("delta", {}).get("content", "") for c in chunks)


def test_stream_penalises_what_it_just_wrote():
    # A, then B (A was penalised); once both are, A leads again.
    assert _stream() == "abaaaa"


def test_penalty_one_leaves_the_stream_alone():
    assert _stream(repetition_penalty=1.0) == "aaaaaa"


def test_helpers():
    logits = torch.tensor([[2.0, -2.0, 1.0]])
    _apply_repetition_penalty(logits, {0, 1}, 2.0)
    assert logits.tolist() == [[1.0, -4.0, 1.0]]
    window, gen = set(), []
    for t in [5, 6, 5]:
        gen.append(t)
        _slide_repetition_window(window, gen, t)
    assert window == {5, 6}


def test_penalty_read_from_the_request():
    assert _repetition_penalty({}) == 1.1
    assert _repetition_penalty({"repetition_penalty": 1.3}) == 1.3
    assert _repetition_penalty({"frequency_penalty": 2}) == 1.2
    assert _repetition_penalty({"repetition_penalty": "x"}) == 1.1
