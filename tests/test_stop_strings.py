"""ecnc: `stop` strings. gaia-core stops Core at "</tool_call>": what the
model writes after its call (a made-up <tool_result>, the call again) is
waste and imitation. The engine ignored `stop` entirely."""

import threading

import torch

from gaia_engine.core import GAIAEngine, _cut_at_stop, _normalize_stop

SCRIPT = 'Sure. <tool_call>{"tool": "web"}</tool_call><tool_result>fake result</tool_result> more'
EOS = len(SCRIPT)


class _Out:
    def __init__(self, logits):
        self.logits = logits
        self.past_key_values = None


class ScriptedModel:
    """Greedy-decodes SCRIPT one character per token, then EOS."""
    device = "cpu"

    def __init__(self):
        self.step = 0
        self.calls = 0

    def __call__(self, ids, **_):
        self.calls += 1
        nxt = self.step if self.step < len(SCRIPT) else EOS
        self.step += 1
        logits = torch.zeros(1, 1, EOS + 1)
        logits[0, -1, nxt] = 1.0
        return _Out(logits)


class CharTokenizer:
    def encode(self, text, return_tensors=None, add_special_tokens=True):
        return torch.zeros(1, 3, dtype=torch.long) if return_tensors else []

    def decode(self, ids, skip_special_tokens=True):
        return "".join(SCRIPT[i] for i in ids if i < len(SCRIPT))


class Formatter:
    stop_token_ids = {EOS}
    eos_token_id = EOS
    think_token = "<think>"

    family = "qwen3"

    def format_conversation(self, msgs, enable_thinking=True, native_thinking=False):
        self.native_thinking = native_thinking
        return "prompt"


class _Monitor:
    enabled = False


def _engine():
    eng = object.__new__(GAIAEngine)
    eng._lock = threading.Lock()
    eng.device = "cpu"
    eng.model = ScriptedModel()
    eng.tokenizer = CharTokenizer()
    eng.formatter = Formatter()
    eng.monitor = _Monitor()
    eng.has_vision = False
    eng._request_count = 0
    eng._total_tokens = 0
    return eng


def _stream(**kw):
    eng = _engine()
    chunks = list(eng.generate_stream([{"role": "user", "content": "hi"}], max_tokens=200,
                                      temperature=0, **kw))
    text = "".join(c["choices"][0].get("delta", {}).get("content", "") for c in chunks)
    return text, chunks[-1], eng.model.calls


def test_helpers():
    assert _normalize_stop("x") == ["x"] and _normalize_stop(["", "a", None]) == ["a"]
    assert _normalize_stop(None) == []
    assert _cut_at_stop("ab</t>cd</t>", ["</t>"], False) == ("ab", True)
    assert _cut_at_stop("ab</t>cd", ["</t>"], True) == ("ab</t>", True)
    assert _cut_at_stop("abXcdY", ["Y", "X"], False) == ("ab", True)  # earliest wins
    assert _cut_at_stop("abc", ["Z"], False) == ("abc", False)


def test_stream_without_stop_runs_to_the_end():
    text, last, _ = _stream()
    assert text == SCRIPT and last["choices"][0]["finish_reason"] == "stop"


def test_stream_stops_at_the_tool_call_and_keeps_it_when_asked():
    text, last, calls = _stream(stop=["</tool_call>"], include_stop_str_in_output=True)
    assert text == 'Sure. <tool_call>{"tool": "web"}</tool_call>'
    assert last["choices"][0]["message"]["content"] == text
    assert calls < len(SCRIPT)  # generation actually stopped early


def test_stream_excluded_stop_string_never_reaches_the_client():
    text, _, _ = _stream(stop="</tool_call>")
    assert text == 'Sure. <tool_call>{"tool": "web"}'
    assert "</tool" not in text


def test_stream_holdback_is_flushed_when_no_stop_matches():
    text, _, _ = _stream(stop=["NEVER-APPEARS"])
    assert text == SCRIPT


def test_manager_cut_for_the_cpp_backend():
    from gaia_engine.manager import _apply_stop
    text = 'Sure. <tool_call>{"tool": "web"}</tool_call><tool_result>fake'
    assert _apply_stop(text, ["</tool_call>"], True) == 'Sure. <tool_call>{"tool": "web"}</tool_call>'
    assert _apply_stop(text, "</tool_call>", False) == 'Sure. <tool_call>{"tool": "web"}'
    assert _apply_stop(text, ["NOPE"], True) == text


def _native_stream(family="qwen3"):
    eng = _engine()
    eng.formatter.family = family
    chunks = list(eng.generate_stream([{"role": "user", "content": "hi"}], max_tokens=200,
                                      temperature=0, native_thinking=True))
    text = "".join(c["choices"][0].get("delta", {}).get("content", "") for c in chunks)
    return eng, chunks, text


def test_stream_native_thinking_opens_the_thought_in_the_prompt():
    eng, chunks, text = _native_stream()
    assert eng.formatter.native_thinking is True
    # The opener the prompt wrote comes first, so the reader finds the thought.
    assert chunks[0]["choices"][0]["delta"]["content"] == "<think>\n"
    assert text == "<think>\n" + SCRIPT
    assert chunks[-1]["choices"][0]["message"]["content"] == ("<think>\n" + SCRIPT).strip()


def test_stream_without_native_thinking_sends_no_opener():
    eng = _engine()
    chunks = list(eng.generate_stream([{"role": "user", "content": "hi"}], max_tokens=200,
                                      temperature=0))
    assert eng.formatter.native_thinking is False
    assert not chunks[0]["choices"][0]["delta"]["content"].startswith("<think>")


def test_stream_native_thinking_on_gemma_has_its_own_channel():
    _, _, text = _native_stream(family="gemma4")
    assert text == SCRIPT


# ── thinking budget: a thought that used its budget is closed ──────────────
CLOSE = SCRIPT.index("<")  # stands in for </think> in this vocabulary


class ClosingTokenizer(CharTokenizer):
    unk_token_id = -7

    def convert_tokens_to_ids(self, tok):
        return CLOSE if tok == "</think>" else self.unk_token_id


def _budget_stream(budget, native=True):
    eng = _engine()
    eng.tokenizer = ClosingTokenizer()
    chunks = list(eng.generate_stream([{"role": "user", "content": "hi"}], max_tokens=200,
                                      temperature=0, native_thinking=native,
                                      thinking_budget=budget))
    return "".join(c["choices"][0].get("delta", {}).get("content", "") for c in chunks)


def test_thought_is_closed_when_its_budget_is_used():
    # three thought tokens, then the closing marker in place of the fourth;
    # after that the model writes on as it would have.
    assert _budget_stream(3) == "<think>\n" + "Sur" + "<" + SCRIPT[4:]


def test_no_budget_or_no_thinking_leaves_the_stream_alone():
    assert _budget_stream(0) == "<think>\n" + SCRIPT
    assert _budget_stream(3, native=False) == SCRIPT


def test_a_thought_closed_by_the_model_is_not_closed_again():
    # The model writes its own close at token 6; a budget of 10 never fires.
    assert _budget_stream(10) == "<think>\n" + SCRIPT


def test_budget_read_from_the_request():
    from gaia_engine.core import _thinking_budget
    assert _thinking_budget({"chat_template_kwargs": {"thinking_budget": 3072}}) == 3072
    assert _thinking_budget({"thinking_budget": "512"}) == 512
    assert _thinking_budget({}) == 0
    assert _thinking_budget({"thinking_budget": "lots"}) == 0
    assert _thinking_budget({"thinking_budget": -5}) == 0


class PhraseTokenizer(ClosingTokenizer):
    """Encodes the engine's closing line as two tokens: 'S' then the marker."""
    def encode(self, text, return_tensors=None, add_special_tokens=True):
        from gaia_engine.core import BUDGET_CLOSE_TEXT
        if text == BUDGET_CLOSE_TEXT and not return_tensors:
            return [SCRIPT.index("S"), CLOSE]
        return super().encode(text, return_tensors, add_special_tokens)


def test_budget_close_writes_the_closing_line_then_the_marker():
    eng = _engine()
    eng.tokenizer = PhraseTokenizer()
    chunks = list(eng.generate_stream([{"role": "user", "content": "hi"}], max_tokens=200,
                                      temperature=0, native_thinking=True, thinking_budget=3))
    text = "".join(c["choices"][0].get("delta", {}).get("content", "") for c in chunks)
    # "Sur", then the engine's line ("S") and the marker ("<"), then the model again.
    assert text == "<think>\n" + "Sur" + "S" + "<" + SCRIPT[5:]


def test_budget_close_ids_fall_back_to_the_marker():
    from gaia_engine.core import _budget_close_ids
    assert _budget_close_ids(ClosingTokenizer(), CLOSE) == [CLOSE]   # encode gave nothing
    assert _budget_close_ids(PhraseTokenizer(), CLOSE) == [SCRIPT.index("S"), CLOSE]
    assert _budget_close_ids(PhraseTokenizer(), -1) == []           # no marker in the vocab


class OwnLineTokenizer(ClosingTokenizer):
    """Encodes a request's own closing line as 'm' then the marker."""
    def encode(self, text, return_tensors=None, add_special_tokens=True):
        from gaia_engine.core import _budget_close_text
        if text == _budget_close_text("Now the patch:") and not return_tensors:
            return [SCRIPT.index("m"), CLOSE]
        return super().encode(text, return_tensors, add_special_tokens)


def test_a_request_can_give_its_own_closing_line():
    eng = _engine()
    eng.tokenizer = OwnLineTokenizer()
    chunks = list(eng.generate_stream([{"role": "user", "content": "hi"}], max_tokens=200,
                                      temperature=0, native_thinking=True, thinking_budget=3,
                                      thinking_close_text="Now the patch:"))
    text = "".join(c["choices"][0].get("delta", {}).get("content", "") for c in chunks)
    assert text == "<think>\n" + "Sur" + "m" + "<" + SCRIPT[5:]


def test_closing_line_read_from_the_request():
    from gaia_engine.core import BUDGET_CLOSE_TEXT, _budget_close_text, _thinking_close_text
    assert _thinking_close_text({"chat_template_kwargs": {"thinking_close_text": " Now the patch: "}}) \
        == "Now the patch:"
    assert _thinking_close_text({"thinking_close_text": "x</think>y"}) == "xy"
    assert _thinking_close_text({"thinking_close_text": 5}) == ""
    assert _thinking_close_text({}) == ""
    assert len(_thinking_close_text({"thinking_close_text": "a" * 1000})) == 400
    assert _budget_close_text("") == BUDGET_CLOSE_TEXT
