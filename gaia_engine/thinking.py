"""A thought's budget and how it is closed: shared by the torch and gaia_cpp paths.

No torch here: gaia_cpp engines (Core, and Prime on the GPU from 995m.2) use it
without loading torch.
"""
from __future__ import annotations

# What the engine writes when a thought runs out of budget: a single </think>
# wasn't enough (run 10, 2026-12-11: 12 of 30 answers carried on reasoning
# after it and never wrote the patch), so the thought ends saying it's time
# to answer.
# A request can give its own line (thinking_close_text): the place to say
# what the answer must look like, since a format rule at the end of a long
# prompt fades over a long thought (run 10/11: 13 of 21 unapplied answers
# were a plain code block in place of the patch asked for).
BUDGET_CLOSE_LINE = "That's my thinking time; I'll answer from what I have now."
BUDGET_CLOSE_TEXT = f"\n\n{BUDGET_CLOSE_LINE}\n</think>\n\n"


def budget_close_text(line: str = "") -> str:
    """The text that closes a thought at its budget, with `line` (or the
    default line) said before the closing marker."""
    return f"\n\n{(line or BUDGET_CLOSE_LINE).strip()}\n</think>\n\n"


def thinking_budget(body: dict) -> int:
    """A request's thinking budget in tokens: chat_template_kwargs
    thinking_budget, else top-level thinking_budget; 0 when absent or bad."""
    raw = (body.get("chat_template_kwargs") or {}).get("thinking_budget", body.get("thinking_budget"))
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        return 0


def thinking_close_text(body: dict) -> str:
    """A request's own closing line for a thought cut at its budget:
    chat_template_kwargs thinking_close_text, else top-level; "" when absent.
    Think markers are taken out (the engine writes the one that closes) and
    it is kept short: a line, not a second prompt."""
    raw = (body.get("chat_template_kwargs") or {}).get("thinking_close_text",
                                                         body.get("thinking_close_text"))
    if not isinstance(raw, str):
        return ""
    return raw.replace("</think>", "").replace("<think>", "").strip()[:400]


def native_thinking(body: dict) -> bool:
    """Whether the request asks the engine to open the thought for the model."""
    return bool((body.get("chat_template_kwargs") or {}).get("native_thinking", False))
