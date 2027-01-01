"""8yyn: native thinking opens Gemma's thought channel, as it opens <think> for Qwen.

The 12B Core has no thinking adapter and never opened the channel herself, so
the engine put Qwen's <think> in front of her answer: all of it came back as an
unclosed "thought", the answer was empty, and deliberation asked again.
"""
from types import SimpleNamespace

from gaia_engine.cpp import backend
from gaia_engine.cpp.backend import GaiaCppBackendAdapter

MSGS = [{"role": "system", "content": "You are GAIA."}, {"role": "user", "content": "hi"}]


def _adapter(arch="gemma4", path="/models/core.gguf"):
    a = GaiaCppBackendAdapter.__new__(GaiaCppBackendAdapter)
    a.model_path = path
    a._backend = SimpleNamespace(architecture=lambda: arch)
    return a


def test_native_thinking_opens_the_channel_for_gemma():
    p = _adapter()._build_prompt(MSGS, enable_thinking=True, native_thinking=True)
    assert p.endswith("<|turn>assistant<turn|>\n<|channel>thought\n")


def test_gemma_without_native_thinking_is_unchanged():
    a = _adapter()
    assert a._build_prompt(MSGS, enable_thinking=True).endswith("<|turn>assistant<turn|>\n")
    assert a._build_prompt(MSGS, enable_thinking=False).endswith("<|think|>\n\n<|think|>\n\n")


def test_qwen_still_opens_think():
    p = _adapter("qwen3vl", "/models/prime.gguf")._build_prompt(MSGS, enable_thinking=True, native_thinking=True)
    assert p.endswith("<|im_start|>assistant\n<think>\n")


def test_reopen_puts_back_only_the_opener_the_prompt_wrote():
    assert backend._reopen_thought("x<|channel>thought\n", "why.<channel|>Hi.") == "<|channel>thought\nwhy.<channel|>Hi."
    assert backend._reopen_thought("x<think>\n", "why.</think>Hi.") == "<think>\nwhy.</think>Hi."
    # The bug: a Gemma prompt that opened nothing, and her plain answer.
    assert backend._reopen_thought("<|turn>assistant<turn|>\n", "Hi there.") == "Hi there."


def test_gemma_thought_and_answer_come_back_apart():
    # What generate_json does with her output: put the opener back, then split.
    prompt = _adapter()._build_prompt(MSGS, enable_thinking=True, native_thinking=True)
    thought, answer = backend._split_thought_text(
        backend._reopen_thought(prompt, "They ask about X.<channel|>Here's my answer."))
    assert (thought, answer.strip()) == ("They ask about X.", "Here's my answer.")


def test_gemma_plain_answer_is_not_taken_for_a_thought():
    prompt = _adapter()._build_prompt(MSGS, enable_thinking=True)
    thought, answer = backend._split_thought_text(backend._reopen_thought(prompt, "Just an answer."))
    assert thought is None and answer == "Just an answer."
