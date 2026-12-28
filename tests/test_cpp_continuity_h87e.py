"""h87e (6): the continuity state carried across a gear shift.

save_state wrote the whole live cache, the reply she had just generated
included; restored, that KV (computed a token at a time) could stand in for
the next turn's prompt, which holds the reply. And load_state marked none of
the loaded state as a prompt read, so the live path reused none of it: a
carried state was loaded and then read again.

Needs a real model: GAIA_CPP_TEST_MODEL=/models/prime.gguf (skipped otherwise).
"""
import os

import pytest

MODEL = os.environ.get("GAIA_CPP_TEST_MODEL", "")
pytestmark = pytest.mark.skipif(not (MODEL and os.path.exists(MODEL)), reason="needs GAIA_CPP_TEST_MODEL")


def _turn(u):
    return f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"


SYS = "<|im_start|>system\nYou are a careful assistant. " + "Answer plainly and briefly. " * 200 + "<|im_end|>\n"
A = SYS + _turn("Name three things a lighthouse keeper does every night, one line each.")


def _engine(slots=1):
    from gaia_engine.cpp import gaia_cpp as G
    b = G.LlamaCppBackend(MODEL, 0, [], 4096, 8, 8, "f16", slots)
    b.set_prefix_reuse(True)
    return b


def test_continuity_is_the_prompt_read_and_is_reused(tmp_path, monkeypatch):
    monkeypatch.setenv("GAIA_CPP_REUSE_ALIGN", "512")   # as on the GPU: reuse equals a fresh read
    b1 = _engine()
    r1 = b1.generate(A, 40, 0.0, 1.0, 1, False, 1.0)
    path = str(tmp_path / "state.kv")
    assert b1.save_state(path) == r1.prompt_tokens          # the reply isn't saved
    B = A + r1.text + "<|im_end|>\n" + _turn("Which of those matters most in fog? Two sentences.")
    del b1
    b2 = _engine()
    assert b2.load_state(path) == r1.prompt_tokens
    pinned = [s for s in b2.kv_stats()["snapshots"] if s["pinned"]]
    assert pinned and pinned[0]["prefilled"] == r1.prompt_tokens
    r2 = b2.generate(B, 60, 0.0, 1.0, 1, False, 1.0)
    assert r2.reused_tokens >= 512                            # the carried state is used
    del b2
    r3 = _engine().generate(B, 60, 0.0, 1.0, 1, False, 1.0)
    assert r2.text == r3.text                                 # and answers as a fresh read


@pytest.mark.parametrize("mtp", [False, True])
def test_an_aborted_reply_keeps_the_prompt_read(tmp_path, mtp):
    """A gear shift aborts whatever is running, then saves: the abort emptied
    the whole cache (and every snapshot), so the shift saved 0 tokens."""
    import threading
    import time
    core = os.environ.get("GAIA_CPP_TEST_CORE", "")
    if not (core and os.path.exists(core)):
        pytest.skip("needs GAIA_CPP_TEST_CORE (+ GAIA_CPP_TEST_DRAFT for MTP)")
    from gaia_engine.cpp import gaia_cpp as G
    b = G.LlamaCppBackend(core, 0, [], 4096, 8, 8, "q8_0", 1)
    b.set_prefix_reuse(True)
    if mtp:
        draft = os.environ.get("GAIA_CPP_TEST_DRAFT", "")
        if not (draft and os.path.exists(draft)):
            pytest.skip("needs GAIA_CPP_TEST_DRAFT")
        b.enable_mtp(draft, 3)
    t = "<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n"
    a = "Answer plainly. " * 300 + "\n" + t.format("Write a long story about a lighthouse keeper.")
    out = {}
    th = threading.Thread(target=lambda: out.update(r=b.generate(a, 3000, 0.7, 0.9, 0, False, 1.0)))
    th.start()
    time.sleep(30)          # the prompt read, then some of the reply (CPU, 8 threads)
    b.abort_generation()
    th.join()
    r = out["r"]
    assert r.aborted and r.completion_tokens > 0
    assert b.save_state(str(tmp_path / "s.kv")) >= r.prompt_tokens - 1      # the prompt read is kept
    r2 = b.generate(a + r.text + "<end_of_turn>\n" + t.format("One sentence about fog."), 20, 0.0, 1.0, 1, False, 1.0)
    assert r2.reused_tokens >= r.prompt_tokens - 1 and r2.text.strip()


def test_a_re_read_turn_is_what_is_saved(tmp_path, monkeypatch):
    """Bug 8: an internal check ran after her turn, so the live KV held the
    check. The save reads her turn back in (max_tokens 0) and saves that."""
    monkeypatch.setenv("GAIA_CPP_REUSE_ALIGN", "512")
    b1 = _engine()
    r1 = b1.generate(A, 40, 0.0, 1.0, 1, False, 1.0)
    check = "<|im_start|>system\nReply YES or NO.<|im_end|>\n" + _turn("Is the sky green?")
    b1.generate(check, 3, 0.0, 1.0, 1, False, 1.0)
    rr = b1.generate(A, 0, 0.0, 1.0, 1, False, 1.0)
    assert rr.prompt_tokens == r1.prompt_tokens and rr.completion_tokens == 0
    path = str(tmp_path / "state.kv")
    assert b1.save_state(path) == r1.prompt_tokens
    B = A + r1.text + "<|im_end|>\n" + _turn("Which of those matters most in fog? Two sentences.")
    del b1
    b2 = _engine()
    assert b2.load_state(path) == r1.prompt_tokens
    assert b2.generate(B, 20, 0.0, 1.0, 1, False, 1.0).reused_tokens >= 512


def test_with_slots_the_state_saved_is_the_last_request_and_loads_where_slots_look(tmp_path, monkeypatch):
    """Bug 5: with slots (Prime on the GPU runs 3) every request runs in a
    slot's sequence, but save_state saved sequence 0 (re-read 1676 tokens,
    saved 587, 2026-12-26) and load_state loaded into it, where no slot looks."""
    monkeypatch.setenv("GAIA_CPP_REUSE_ALIGN", "512")
    b1 = _engine(3)
    r1 = b1.generate(A, 40, 0.0, 1.0, 1, False, 1.0)
    check = "<|im_start|>system\nReply YES or NO.<|im_end|>\n" + _turn("Is the sky green?")
    b1.generate(check, 3, 0.0, 1.0, 1, False, 1.0)
    b1.generate(A, 0, 0.0, 1.0, 1, False, 1.0)          # the re-read before a save
    path = str(tmp_path / "state.kv")
    assert b1.save_state(path) == r1.prompt_tokens
    B = A + r1.text + "<|im_end|>\n" + _turn("Which of those matters most in fog? Two sentences.")
    del b1
    b2 = _engine(3)
    assert b2.load_state(path) == r1.prompt_tokens
    assert r1.prompt_tokens in b2.kv_stats()["slot_prefilled_tokens"]
    r2 = b2.generate(B, 40, 0.0, 1.0, 1, False, 1.0)
    assert r2.reused_tokens >= 512
    del b2
    assert r2.text == _engine(3).generate(B, 40, 0.0, 1.0, 1, False, 1.0).text


def test_a_state_saved_under_an_adapter_is_used_only_under_it(tmp_path, monkeypatch):
    """Bug 7: a state saved under an adapter, restored into an engine
    without it, waits; when the adapter is loaded it is restored and reused,
    and answers as a fresh read under that adapter does."""
    adapter = os.environ.get("GAIA_CPP_TEST_ADAPTER", "")
    if not (adapter and os.path.exists(adapter)):
        pytest.skip("needs GAIA_CPP_TEST_ADAPTER")
    from gaia_engine.cpp.backend import GaiaCppBackendAdapter
    monkeypatch.setenv("GAIA_CPP_REUSE_ALIGN", "512")
    monkeypatch.setenv("GAIA_CPP_CONTINUITY_DIR", str(tmp_path / "c"))
    a = GaiaCppBackendAdapter(MODEL, 0, 4096, 8)
    assert a.load_adapter(adapter, 0.5)
    r1 = a._backend.generate(A, 40, 0.0, 1.0, 1, False, 1.0)
    a._last_prompt = A
    assert a.save_continuity()["tokens"] == r1.prompt_tokens
    B = A + r1.text + "<|im_end|>\n" + _turn("Which of those matters most in fog? Two sentences.")
    del a
    b = GaiaCppBackendAdapter(MODEL, 0, 4096, 8)
    assert b.restore_continuity().get("reason") == "adapters differ"
    assert b.load_adapter(adapter, 0.5)                  # restored now
    r2 = b._backend.generate(B, 40, 0.0, 1.0, 1, False, 1.0)
    assert r2.reused_tokens >= 512
    del b
    c = GaiaCppBackendAdapter(MODEL, 0, 4096, 8)
    c.load_adapter(adapter, 0.5)
    assert r2.text == c._backend.generate(B, 40, 0.0, 1.0, 1, False, 1.0).text


def test_a_short_check_does_not_take_the_conversations_slot(monkeypatch):
    """dfs3: a request took the free slot sharing the most tokens, and a check
    sharing only the opening tokens beat an empty slot; the conversation and
    the check took turns in slot 0, and each turn reused nothing."""
    monkeypatch.setenv("GAIA_CPP_REUSE_ALIGN", "512")
    b = _engine(3)
    r1 = b.generate(A, 40, 0.0, 1.0, 1, False, 1.0)
    check = "<|im_start|>system\nAnswer yes or no.<|im_end|>\n" + _turn("Is fog wet?")
    b.generate(check, 4, 0.0, 1.0, 1, False, 1.0)
    B = A + r1.text + "<|im_end|>\n" + _turn("Which of those matters most in fog? Two sentences.")
    r2 = b.generate(B, 20, 0.0, 1.0, 1, False, 1.0)
    assert r2.reused_tokens >= 512
    assert b.generate(check, 4, 0.0, 1.0, 1, False, 1.0).reused_tokens == 0   # too short to reuse; still apart
    assert b.generate(B, 20, 0.0, 1.0, 1, False, 1.0).reused_tokens >= 512


def test_a_restored_state_outlasts_the_checks_before_her_reply(tmp_path, monkeypatch):
    """yj81.1: after a gear shift a warm-up, the entity extraction and the goal
    check each took an idle slot; with three slots the third evicted the
    restored conversation (the oldest), and her reply reused nothing."""
    monkeypatch.setenv("GAIA_CPP_REUSE_ALIGN", "512")
    b1 = _engine(3)
    r1 = b1.generate(A, 40, 0.0, 1.0, 1, False, 1.0)
    path = str(tmp_path / "state.kv")
    assert b1.save_state(path) == r1.prompt_tokens
    del b1
    b2 = _engine(3)
    assert b2.load_state(path) == r1.prompt_tokens
    for q in ("The quiet morning light came over the hills. " * 8, "Extract key entities: fog.", "What is the goal?"):
        b2.generate("<|im_start|>system\nBe brief.<|im_end|>\n" + _turn(q), 2, 0.0, 1.0, 1, False, 1.0)
    B = A + r1.text + "<|im_end|>\n" + _turn("Which of those matters most in fog? Two sentences.")
    assert b2.generate(B, 20, 0.0, 1.0, 1, False, 1.0).reused_tokens >= 512
    # once used, it is an ordinary slot again: four more prompts can take it
    for q in ("one", "two", "three", "four"):
        b2.generate("<|im_start|>system\nBe brief.<|im_end|>\n" + _turn(q * 3), 2, 0.0, 1.0, 1, False, 1.0)
