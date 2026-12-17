"""995m.2: Prime on gaia_cpp keeps the torch path's thinking budget.

The thought runs to its budget; if still open, the engine writes the closing
line and </think>, and the reply continues from there with the rest of the
room. A thought that closes in time is left alone.
"""
import threading
from types import SimpleNamespace

from gaia_engine.cpp.backend import GaiaCppBackendAdapter
from gaia_engine.thinking import budget_close_text

MSGS = [{"role": "system", "content": "You are GAIA."}, {"role": "user", "content": "add two numbers"}]


class _Backend:
    """Writes the given words one token each; records each call's prompt."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def architecture(self):
        return "qwen3vl"

    def generate_stream(self, prompt, cb, max_tokens, *rest):
        self.prompts.append(prompt)
        words = self.replies.pop(0)[:max_tokens]
        for w in words:
            cb(w)
        return SimpleNamespace(text="".join(words), prompt_tokens=10, completion_tokens=len(words),
                               reused_tokens=0, evaluated_tokens=10, snapshot_restored=False,
                               draft_tokens=0, draft_accepted=0, hidden_states={})


def _adapter(backend):
    a = GaiaCppBackendAdapter.__new__(GaiaCppBackendAdapter)
    a.model_path, a._backend, a.capture_layers = "/models/prime.gguf", backend, []
    a._request_lock, a._kv_control, a.tier = threading.Lock(), False, "prime"
    a._template_thinks = lambda: True
    return a


def test_a_thought_at_its_budget_is_closed_and_the_answer_follows():
    thought = ["hmm "] * 4
    b = _Backend(thought, ["def add(a, b): ", "return a + b"])
    out = _adapter(b).generate_json(MSGS, max_tokens=10, native_thinking=True, thinking_budget=4,
                                    thinking_close_text="Now the code:")
    msg = out["choices"][0]["message"]
    assert msg["content"] == "def add(a, b): return a + b"
    assert msg["reasoning_content"].startswith("hmm") and "Now the code:" in msg["reasoning_content"]
    assert b.prompts[0].endswith("<|im_start|>assistant\n<think>\n")
    assert b.prompts[1] == b.prompts[0] + "hmm " * 4 + budget_close_text("Now the code:")
    assert out["usage"]["completion_tokens"] == 4 + 2


def test_a_thought_that_closes_in_time_is_left_alone():
    b = _Backend(["ok", "</think>", "\n\n", "4"])
    out = _adapter(b).generate_json(MSGS, max_tokens=10, native_thinking=True, thinking_budget=8)
    assert out["choices"][0]["message"]["content"] == "4"
    assert len(b.prompts) == 1


def test_the_stream_carries_the_closing_line():
    b = _Backend(["x "] * 3, ["done"])
    chunks = []
    _adapter(b).stream_to_writer(MSGS, max_tokens=8, write_fn=chunks.append, native_thinking=True,
                                 thinking_budget=3)
    body = b"".join(chunks).decode()
    assert "That's my thinking time" in body and '"content": "done"' in body


def test_without_a_budget_nothing_changes():
    b = _Backend(["</think>", "4"])
    _adapter(b).stream_to_writer(MSGS, max_tokens=8, write_fn=lambda c: None)
    assert len(b.prompts) == 1 and b.prompts[0].endswith("<|im_start|>assistant\n")
