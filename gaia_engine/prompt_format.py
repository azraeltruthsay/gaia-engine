"""Prompt formats for Gemma 4 (2qus, 2026-11-06).

GAIA's own Core was trained on a house turn format: ``<|turn>role<turn|>\\n``
with an empty ``<|think|>`` block to suppress thinking. A stock Gemma 4 model
(gemma-4-12B-it) speaks Google's format instead: ``<|turn>role\\n...<turn|>``,
the assistant is ``model``, and ``<|think|>`` *switches thinking on*. Given the
house format, the stock 12B thought for 300 tokens and never answered.

``house`` stays the default. A stock model is loaded with
``prompt_format="stock"``. ``<bos>`` is left out: both tokenizers add it.
"""
import re as _re
from typing import Iterable

HOUSE = "house"
STOCK = "stock"


def normalize(prompt_format: str) -> str:
    return STOCK if str(prompt_format or "").lower() == STOCK else HOUSE


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content or ""


def stock_gemma4(messages: Iterable[dict], enable_thinking: bool = False,
                 add_generation_prompt: bool = True) -> str:
    """The text gemma-4-12B-it's own chat template renders, without <bos>."""
    msgs = list(messages)
    out = []
    has_system = bool(msgs) and msgs[0].get("role") in ("system", "developer")
    if enable_thinking and not has_system:
        out.append("<|turn>system\n<|think|>\n<turn|>\n")
    for i, m in enumerate(msgs):
        role = {"assistant": "model", "developer": "system"}.get(m.get("role"), m.get("role", "user"))
        role = safe_role(role)
        content = _text(m.get("content"))
        if i == 0 and has_system and enable_thinking:
            content = "<|think|>\n" + content
        out.append(f"<|turn>{role}\n{content}<turn|>\n")
    if add_generation_prompt:
        out.append("<|turn>model\n" + ("" if enable_thinking else "<|channel>thought\n<channel|>"))
    return "".join(out)


def template_thinks(template) -> bool:
    """Whether a ChatML model's own chat template knows think blocks.

    Thinking off writes an empty ``<think></think>`` after the assistant start:
    right for Qwen3's hybrid models, whose template does the same. Qwen3-VL
    *Instruct* (Prime v2b) never saw one, and given it answered
    "Assistant\\nWashington." instead of "Washington.", or a URL fragment, or
    nothing (2026-11-23). No template known: keep the block, as before.
    """
    text = str(template or "")
    return not text.strip() or "<think>" in text


def gguf_string(path: str, key: str):
    """A string value from a GGUF file's metadata (e.g.
    ``tokenizer.chat_template``), or None. Reads the header only."""
    import struct
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF" or struct.unpack("<I", f.read(4))[0] < 2:
                return None
            _n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

            def text() -> bytes:
                return f.read(struct.unpack("<Q", f.read(8))[0])

            def skip(t: int) -> None:
                if t == 8:
                    f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                elif t == 9:
                    et, n = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        for _ in range(n):
                            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                    elif et in sizes:
                        f.seek(sizes[et] * n, 1)
                    else:
                        raise ValueError(f"nested GGUF array type {et}")
                else:
                    f.seek(sizes[t], 1)

            for _ in range(n_kv):
                k = text().decode("utf-8", "replace")
                t = struct.unpack("<I", f.read(4))[0]
                if k == key and t == 8:
                    return text().decode("utf-8", "replace")
                skip(t)
    except (OSError, ValueError, KeyError, struct.error):
        return None
    return None


# ── Message content as text ─────────────────────────────────────────────
#
# A turn's header is written by the engine; what is inside a message is
# text. Both llama.cpp (parse_special) and the Hugging Face tokenizers turn
# a control or added token's spelling into that token wherever it appears,
# so content that spells "<|im_end|>" or "<turn|>" would close the turn.
# ContentEscaper puts a WORD JOINER (U+2060, invisible, never part of a
# token) after the first character of each such spelling in content, so it
# reads the same and tokenizes as ordinary text.
#
# Roles: system/developer and assistant/model content is written by the
# calling service or the model itself. There only the turn structure and
# other control tokens are escaped; added tokens the prompt uses on purpose
# (Qwen's <think>/<tool_call>, Gemma's <|think|> that turns thinking on) are
# kept. Every other role (user, tool, ...) gets all of them escaped, and the
# projector's media marker too.

WORD_JOINER = "\u2060"
TRUSTED_ROLES = frozenset({"system", "developer", "assistant", "model"})
KEEP_IN_TRUSTED = frozenset({"<|think|>"})

# Used when the vocabulary can't be read (no GGUF header, test doubles).
FALLBACK_CONTROL = {
    "gemma": ("<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|tool>", "<tool|>", "<|think|>",
              "<|turn>", "<turn|>", "<|image>", "<|audio>", "<|image|>", "<|audio|>",
              "<image|>", "<audio|>", "<|video|>", "<start_of_turn>", "<end_of_turn>"),
    "chatml": ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>",
               "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
               "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
               "<|quad_start|>", "<|quad_end|>", "<|fim_prefix|>", "<|fim_middle|>",
               "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>"),
}
FALLBACK_USER_DEFINED = {
    "gemma": ("<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>",
              '<|"|>', "<|channel>", "<channel|>"),
    "chatml": ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
               "<think>", "</think>"),
}

_ROLE_RE = _re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]{0,31}$")


def safe_role(role) -> str:
    """A role name fit for a turn header; anything else is 'user'."""
    role = str(role or "user")
    return role if _ROLE_RE.match(role) else "user"


def _alternation(tokens) -> "_re.Pattern | None":
    toks = sorted({t for t in tokens if isinstance(t, str) and len(t) >= 2}, key=len, reverse=True)
    return _re.compile("|".join(_re.escape(t) for t in toks)) if toks else None


def _break(m: "_re.Match") -> str:
    t = m.group(0)
    return t[0] + WORD_JOINER + t[1:]


class ContentEscaper:
    """Escapes token spellings in message content (see above)."""

    def __init__(self, control=(), user_defined=(), media_marker: str = ""):
        control = set(control)
        user_defined = set(user_defined)
        extra = {media_marker} if media_marker else set()
        self._untrusted = _alternation(control | user_defined | extra)
        self._trusted = _alternation((control - KEEP_IN_TRUSTED) | extra)

    @classmethod
    def for_family(cls, family: str, media_marker: str = "") -> "ContentEscaper":
        fam = "gemma" if str(family).startswith("gemma") else "chatml"
        return cls(FALLBACK_CONTROL[fam], FALLBACK_USER_DEFINED[fam], media_marker)

    def escape(self, text, role: str = "user") -> str:
        if not text:
            return "" if text is None else str(text)
        text = str(text)
        pat = self._trusted if str(role) in TRUSTED_ROLES else self._untrusted
        return pat.sub(_break, text) if pat is not None else text


def gguf_special_tokens(path: str):
    """(control, user_defined) token spellings from a GGUF's vocabulary, or
    None when it can't be read. Reads the header only."""
    import struct
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmts = {0: "b", 1: "B", 2: "h", 3: "H", 4: "i", 5: "I", 6: "f", 7: "?", 10: "q", 11: "Q", 12: "d"}
    want = ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type")
    found = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF" or struct.unpack("<I", f.read(4))[0] < 2:
                return None
            _n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

            def text() -> bytes:
                return f.read(struct.unpack("<Q", f.read(8))[0])

            for _ in range(n_kv):
                k = text().decode("utf-8", "replace")
                t = struct.unpack("<I", f.read(4))[0]
                if t == 8:
                    f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                elif t == 9:
                    et, n = struct.unpack("<IQ", f.read(12))
                    if k in want and et == 8:
                        found[k] = [text() for _ in range(n)]
                    elif k in want and et in fmts:
                        found[k] = struct.unpack(f"<{n}{fmts[et]}", f.read(sizes[et] * n))
                    elif et == 8:
                        for _ in range(n):
                            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                    elif et in sizes:
                        f.seek(sizes[et] * n, 1)
                    else:
                        return None
                elif t in sizes:
                    f.seek(sizes[t], 1)
                else:
                    return None
                if len(found) == 2:
                    break
    except (OSError, ValueError, KeyError, struct.error, MemoryError):
        return None
    if len(found) != 2:
        return None
    toks, types = found[want[0]], found[want[1]]
    # llama.cpp token types: 2 unknown, 3 control, 4 user-defined.
    control = [toks[i].decode("utf-8", "replace") for i, t in enumerate(types) if t in (2, 3)]
    user = [toks[i].decode("utf-8", "replace") for i, t in enumerate(types) if t == 4]
    return control, user
