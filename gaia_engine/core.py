"""
GAIA Inference Engine — purpose-built inference for self-aware AI.

Not a general-purpose inference server. Optimized for:
- Single user, single GPU
- Sub-100ms latency on cached requests
- Hidden state access at every layer (polygraph)
- KV cache management with thought snapshots
- GPU↔CPU device migration
- Speculative decoding (Nano drafts, Core/Prime verifies)

Performance stack:
- torch.compile with reduce-overhead mode
- FlashAttention via SDPA
- Static KV cache pre-allocation
- Fused generation loop (minimize Python overhead)
- Optional: speculative decoding across tiers
"""

import collections
import copy
import gc
import hashlib
import json
import logging
import os
import re
import time
import threading
import uuid
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from urllib.parse import urlparse, parse_qs

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger("GAIA.Engine")

# ── Performance: configurable SAE sample rate ────────────────────────────────
from gaia_engine import service_guard as _guard
from gaia_engine.config import SAE_SAMPLE_RATE as _SAE_SAMPLE_RATE
from gaia_engine.config import SAE_ATLAS_LAYERS as _SAE_ATLAS_LAYERS
from gaia_engine.config import SAE_ATLAS_PATH as _SAE_ATLAS_PATH
from gaia_engine.config import SAE_STREAM_EVERY_N as _SAE_STREAM_EVERY_N

# Disable gradient computation globally for inference (not just per-call)
torch.set_grad_enabled(False)


# ── Activation JSONL Writer ──────────────────────────────────────────────────

# Size-based rotation: the stream had grown to 1GB, and graph decode (uapv)
# writes ~4x faster. Past the cap the file is renamed to <path>.1 (replacing
# the previous one), so at most two caps' worth stays on disk. gaia-web's tail
# already handles this: it restarts from the top when the file shrinks.
_ACTIVATION_STREAM_MAX_BYTES = int(float(os.environ.get("ACTIVATION_STREAM_MAX_MB", "256")) * 2 ** 20)


def _rotate_activation_stream(path: str, max_bytes: int = None) -> bool:
    """Rename `path` to `path.1` once it reaches `max_bytes`; True if rotated."""
    limit = _ACTIVATION_STREAM_MAX_BYTES if max_bytes is None else max_bytes
    try:
        if limit > 0 and os.path.getsize(path) >= limit:
            os.replace(path, path + ".1")
            return True
    except OSError:
        pass  # missing file, or another writer rotated it first
    return False


def _write_activation(tier, token, token_idx, session_id, snapshot, labels=None, turn_id="", model=""):
    """Write per-token activation data to JSONL.

    Each sampled layer keeps its own values, so a loud deep layer can't crowd out
    an early one (ranked together, layers up to 16 appeared on 0.3% of Prime's
    tokens): `n` loudest neurons, and where an atlas covers the layer, `z` neurons
    furthest from their usual level and `f` SAE features. `features` is the short
    list the Neural Mind Map draws. Never raises: inference must not crash for this.
    """
    from datetime import datetime, timezone

    features, layers = [], {}
    for layer_key, data in (snapshot or {}).items():
        try:
            layer_idx = int(layer_key.split("_")[1])
        except (IndexError, ValueError):
            continue
        neurons = [[int(i), float(v)] for i, v in zip(data.get("top_5_indices", []), data.get("top_5_values", []))]
        row = {"l2": data.get("l2_norm"), "n": neurons}
        for key in ("z", "f"):
            if data.get(key):
                row[key] = data[key]
        layers[str(layer_idx)] = row
        names = (labels or {}).get(layer_idx, {})
        if data.get("f"):
            features += [{"idx": i, "strength": v, "layer": layer_idx, "label": names.get(i, f"feature_{i}")}
                         for i, v in data["f"][:3]]
        else:
            features += [{"idx": i, "strength": v, "layer": layer_idx, "label": f"neuron_{i}"} for i, v in neurons[:1]]
    features.sort(key=lambda f: f["strength"], reverse=True)

    line = json.dumps({
        "ts": datetime.now(timezone.utc).isoformat(),
        "tier": tier,
        "model": model,
        "token": token,
        "token_idx": token_idx,
        "session_id": session_id or "",
        "turn_id": turn_id or "",
        "features": features[:10],
        "layers": layers,
    })

    try:
        from gaia_engine.config import ACTIVATION_STREAM_PATH
        log_path = ACTIVATION_STREAM_PATH
        _rotate_activation_stream(log_path)
        with open(log_path, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass  # Never crash inference for visualization


# ── Static KV Cache ──────────────────────────────────────────────────────────

class StaticKVCache:
    """Pre-allocated KV cache to avoid dynamic allocation per token.

    Standard generation allocates new tensors for each token's key/value
    states. This pre-allocates a fixed buffer and writes into it,
    eliminating allocation overhead during generation.
    """

    def __init__(self, model, max_seq_len: int = 4096, device: str = "cuda"):
        self.max_seq_len = max_seq_len
        self.device = "cuda" if device == "gpu" else device
        self.position = 0

        # Extract model config
        config = model.config
        if hasattr(config, 'text_config'):
            config = config.text_config

        self.num_layers = getattr(config, 'num_hidden_layers', 24)
        self.num_kv_heads = getattr(config, 'num_key_value_heads', getattr(config, 'num_attention_heads', 8))
        self.head_dim = getattr(config, 'head_dim', getattr(config, 'hidden_size', 2048) // getattr(config, 'num_attention_heads', 8))

        # Pre-allocate buffers (only for standard attention models — Qwen3)
        # For Qwen3.5 hybrid, we fall back to dynamic cache
        self.is_standard_attention = not hasattr(config, 'layer_types')

        if self.is_standard_attention:
            self._k_cache = torch.zeros(
                self.num_layers, 1, self.num_kv_heads, max_seq_len, self.head_dim,
                dtype=torch.bfloat16, device=device,
            )
            self._v_cache = torch.zeros(
                self.num_layers, 1, self.num_kv_heads, max_seq_len, self.head_dim,
                dtype=torch.bfloat16, device=device,
            )
            mem_mb = (self._k_cache.nelement() + self._v_cache.nelement()) * 2 / (1024 * 1024)
            logger.info("Static KV cache allocated: %d layers × %d heads × %d seq × %d dim (%.0fMB)",
                        self.num_layers, self.num_kv_heads, max_seq_len, self.head_dim, mem_mb)
        else:
            logger.info("Hybrid attention detected — using dynamic KV cache")

    def reset(self):
        self.position = 0


# ── Activation Monitor ───────────────────────────────────────────────────────

def _read_with_atlas(last_token, sae: dict, k: int = 5) -> dict:
    """One layer read through its SAE, the way sae_trainer encodes: normalize, encode,
    rectify. The norm stats are also each neuron's usual level, so `z` shows what is
    unusual for this token rather than what is always loud."""
    x = last_token.to(dtype=sae["encoder_weight"].dtype)
    norm = (x - sae["norm_mean"]) / sae["norm_std"]
    z = norm.abs().topk(k)
    f = torch.relu(sae["encoder_weight"] @ norm + sae["encoder_bias"]).topk(k)
    # float32 holds every index exactly; bfloat16 would round 4097 to another neuron.
    z_idx, z_val, f_idx, f_val = torch.stack(
        [z.indices.float(), norm[z.indices].float(), f.indices.float(), f.values.float()]).cpu().tolist()
    return {
        "z": [[int(i), round(v, 2)] for i, v in zip(z_idx, z_val)],
        "f": [[int(i), round(v, 3)] for i, v in zip(f_idx, f_val) if v > 0],
    }


class ActivationMonitor:
    """Real-time activation monitoring during inference."""

    def __init__(self):
        self.enabled = True
        self._last_snapshot: Optional[dict] = None
        self._last_timestamp: float = 0.0
        self._captures: int = 0

    def capture(self, hidden_states: tuple, sample_every: int = None, atlas: dict = None) -> dict:
        """Capture activation snapshot from selected layers.

        Args:
            hidden_states: Tuple of hidden states from the model forward pass.
                Can be the full tuple or a pre-filtered dict {layer_idx: tensor}.
            sample_every: Layer sampling interval. Defaults to _SAE_SAMPLE_RATE env var.
        """
        if not self.enabled or hidden_states is None:
            return {}

        if sample_every is None:
            sample_every = _SAE_SAMPLE_RATE

        self._captures += 1
        self._last_timestamp = time.time()

        snapshot = {}

        if isinstance(hidden_states, dict):
            # Pre-filtered dict from selective capture: {layer_idx: tensor}. Every
            # layer is read in one transfer: taken one float at a time, the GPU
            # stalls dozens of times per token (45 -> 26 tok/s logging each token).
            layer_ids = list(hidden_states)
            last = torch.stack([hidden_states[i][0, -1, :] for i in layer_ids]).float()
            top = last.abs().topk(5, dim=-1)
            stats = torch.stack([last.mean(-1), last.std(-1), last.norm(dim=-1)], dim=-1).cpu().tolist()
            top_idx, top_val = top.indices.cpu().tolist(), top.values.cpu().tolist()
            for n, idx in enumerate(layer_ids):
                snapshot[f"layer_{idx}"] = {
                    "mean": stats[n][0],
                    "std": stats[n][1],
                    "l2_norm": stats[n][2],
                    "top_5_indices": top_idx[n],
                    "top_5_values": [round(v, 4) for v in top_val[n]],
                }
                if atlas and idx in atlas:
                    snapshot[f"layer_{idx}"].update(_read_with_atlas(last[n], atlas[idx]))
        else:
            # Full tuple — sample every Nth layer
            num_layers = len(hidden_states)
            sample_layers = [0] + list(range(sample_every, num_layers - 1, sample_every)) + [num_layers - 1]

            for idx in sample_layers:
                if idx >= num_layers:
                    continue
                last_token = hidden_states[idx][0, -1, :]
                abs_vals = last_token.abs()
                top5 = abs_vals.topk(5)
                snapshot[f"layer_{idx}"] = {
                    "mean": float(last_token.mean()),
                    "std": float(last_token.std()),
                    "l2_norm": float(last_token.norm()),
                    "top_5_indices": top5.indices.tolist(),
                    "top_5_values": [round(float(v), 4) for v in top5.values],
                }

        self._last_snapshot = snapshot
        return snapshot

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "captures": self._captures,
            "last_timestamp": self._last_timestamp,
            "last_snapshot": self._last_snapshot,
        }


# ── Thought Manager ──────────────────────────────────────────────────────────

class ThoughtManager:
    """Manages cognitive state snapshots via KV cache."""

    def __init__(self, storage_dir: str = "/shared/thoughts"):
        self._thoughts: Dict[str, dict] = {}
        self._dir = Path(storage_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def hold(self, label: str, kv_state, prefix_len: int,
             segment_hashes: list, context: str = "") -> dict:
        import copy
        metadata = {
            "label": label, "context": context,
            "prefix_tokens": prefix_len,
            "segment_hashes": segment_hashes,
            "timestamp": time.time(),
        }
        self._thoughts[label] = {"kv": copy.deepcopy(kv_state), "meta": metadata}
        (self._dir / f"{label}.json").write_text(json.dumps(metadata, indent=2))
        logger.info("THOUGHT HELD: '%s' (%d tokens)", label, prefix_len)
        return {"ok": True, **metadata}

    def resume(self, label: str) -> Optional[dict]:
        if label not in self._thoughts:
            return None
        return self._thoughts[label]

    def list_all(self) -> dict:
        result = {}
        for label, thought in self._thoughts.items():
            m = thought["meta"]
            result[label] = {
                "context": m.get("context", ""),
                "prefix_tokens": m["prefix_tokens"],
                "age_s": round(time.time() - m["timestamp"], 1),
            }
        return {"thoughts": result, "count": len(result)}

    def drop(self, label: str) -> bool:
        if label in self._thoughts:
            del self._thoughts[label]
            p = self._dir / f"{label}.json"
            if p.exists():
                p.unlink()
            return True
        return False


# ── Response post-processing ────────────────────────────────────────────────

# Trailing artifacts the model sometimes emits after a clean response:
#   '...response text\nassistant'                — fake new-turn header
#   '...response text\n\nassistant\n'           — same with extra newlines
#   '...response text\n<|user|>\nFake question' — fake template loop
#   '...response text\n<image>'                  — leaked image placeholder
#   '...response text\n[Example: simple_instructions]' — annotation leak
#   '...response text\n[Clock: 09:13 PM PDT ...]'    — world-state appendage
# These are training-data residue (see GAIA_Project-kzb). Strip at emit time
# so the response is clean even if the model didn't terminate perfectly.
_TRAILING_ARTIFACT_RE = re.compile(
    r'\s*(?:\n+(?:assistant|user|system)\b.*$)'
    r'|\s*<\|(?:user|assistant|system|image|im_start|im_end)\|?>.*$'
    r'|\s*\[Example:[^\]]*\]\s*$'
    r'|\s*\[Clock:[^\]]*\]\s*$'
    r'|\s*\[(?:User|Assistant|System)\]\s*$',
    re.DOTALL | re.IGNORECASE,
)


_ONLY_CLOCK_RE = re.compile(r'\s*\[Clock:([^\]]*)\]\s*', re.IGNORECASE)


def _collapse_repeated_lines(text: str) -> str:
    """Collapse runs of identical (or near-identical) lines.

    Audio responses from V7 train often loop the same sentence:
      'I hear a dog barking.\\nI hear a dog barking.\\nI hear a dog barking...'
    Engine regex above catches structured artifacts at end-of-string, but
    not this pattern (it's the SAME content repeating, not a fake new turn).

    This function keeps the first occurrence of each line and drops
    consecutive duplicates. Preserves intentional repetition that's part
    of a single response (line-by-line poetry, etc.) by only collapsing
    runs of 2+ identical lines down to one.
    """
    if not text:
        return text
    lines = text.split('\n')
    out: list[str] = []
    prev: str | None = None
    for line in lines:
        stripped = line.strip()
        if stripped and stripped == prev:
            continue  # drop consecutive duplicate
        out.append(line)
        prev = stripped if stripped else None
    return '\n'.join(out)


# Stop strings (OpenAI/vLLM `stop` / `include_stop_str_in_output`, ecnc).
# The token loops check the decoded tail of the generation each step; this
# many tokens covers any reasonable stop string ("</tool_call>" is ~5).
# manager.py keeps its own copy of the cut (_apply_stop): it is stdlib-only
# and must not import this module (torch).
_STOP_TAIL_TOKENS = 24


def _normalize_stop(stop) -> list:
    """`stop` as a list of non-empty strings (OpenAI accepts str or list)."""
    if not stop:
        return []
    if isinstance(stop, str):
        stop = [stop]
    return [s for s in stop if isinstance(s, str) and s]


def _cut_at_stop(text: str, stops: list, include: bool):
    """(text cut at the earliest stop string, whether one was found).
    `include` keeps the stop string (vLLM include_stop_str_in_output)."""
    best = None
    for s_ in stops:
        i = text.find(s_)
        if i >= 0 and (best is None or i < best[0]):
            best = (i, s_)
    if best is None:
        return text, False
    i, s_ = best
    return text[:i + (len(s_) if include else 0)], True


def _clean_response_text(text: str) -> str:
    """Strip trailing chat-template artifacts from a generated response.

    See _TRAILING_ARTIFACT_RE. Idempotent; safe to apply to already-clean text.
    Also collapses repeated-line audio loops (GAIA_Project-6db extension).
    """
    if not text:
        return text
    cleaned = _TRAILING_ARTIFACT_RE.sub('', text)
    cleaned = _collapse_repeated_lines(cleaned)
    if not cleaned.strip():
        # Her whole answer was the clock line ("What time is it?"). That isn't
        # residue trailing a reply: erased, it came back empty.
        only_clock = _ONLY_CLOCK_RE.fullmatch(text)
        if only_clock:
            return only_clock.group(1).strip()
    return cleaned.strip()


def _nf4_attention(model_path: str) -> str:
    """Attention for an NF4 load. Gemma 4 needs eager: sdpa raises
    normal_kernel_cuda errors on its Gemma4ClippableLinear layers. Eager on
    Qwen3-VL grew until a 6,466-token prompt broke the worker, so everything else
    gets sdpa."""
    try:
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
            model_type = json.load(f).get("model_type", "")
    except (OSError, ValueError):
        return "eager"  # unknown: the setting known to load
    return "eager" if "gemma" in model_type else "sdpa"


def _think_close_token_id(tokenizer) -> int:
    """Id of Qwen3's </think>, or -1 when the vocab has none (Gemma 4)."""
    try:
        tid = tokenizer.convert_tokens_to_ids("</think>")
    except Exception:
        return -1
    if tid is None or tid == getattr(tokenizer, "unk_token_id", None):
        return -1
    return tid


def _split_thought_tokens(tokenizer, generated: list):
    """Separate Gemma 4's native thought channel from the answer.

    With <|think|> at the top of the system turn, Gemma 4 writes
    <|channel>thought\n...<channel|> before its answer. Decoding with
    skip_special_tokens drops the two markers and runs the thought into the
    answer, so split by token id first (h1ok). Returns (thought, answer_ids):
    thought is None when there is no channel; a channel cut off before
    <channel|> is all thought and leaves no answer.
    """
    try:
        open_id = tokenizer.convert_tokens_to_ids("<|channel>")
        close_id = tokenizer.convert_tokens_to_ids("<channel|>")
    except Exception:
        return None, generated
    unk = getattr(tokenizer, "unk_token_id", None)
    if open_id in (None, unk) or close_id in (None, unk) or open_id not in generated:
        return None, generated
    start = generated.index(open_id) + 1
    end = generated.index(close_id, start) if close_id in generated[start:] else len(generated)
    thought = tokenizer.decode(generated[start:end], skip_special_tokens=True)
    thought = re.sub(r"^thought\s*\n?", "", thought).strip()
    return thought, generated[:start - 1] + generated[end + 1:]


# ── Chat Template Formatting ────────────────────────────────────────────────

class ChatFormatter:
    """Model-family-aware message formatting.

    Replaces hardcoded ChatML (<|im_start|>/<|im_end|>) with dynamic
    formatting based on the tokenizer's special tokens. Supports:
    - Qwen (ChatML): <|im_start|>role\\n...<|im_end|>
    - Gemma 4: <|turn>role<turn|>...
    - Fallback: ChatML (safe default for unknown models)
    """

    def __init__(self, tokenizer, prompt_format: str = "house"):
        from gaia_engine.prompt_format import normalize
        self.tokenizer = tokenizer
        self.prompt_format = normalize(prompt_format)
        self.family = self._detect_family()
        from gaia_engine.prompt_format import template_thinks
        self.thinks = template_thinks(getattr(tokenizer, "chat_template", None))
        logger.info("ChatFormatter: detected model family '%s'%s", self.family,
                    "" if self.thinks else " (template has no think blocks)")

    def _detect_family(self) -> str:
        """Detect model family from tokenizer special tokens."""
        # Gemma 4: has sot_token (<|turn>) and eot_token (<turn|>)
        if getattr(self.tokenizer, 'sot_token', None) == '<|turn>':
            return "gemma4"
        # Qwen/ChatML: vocab contains <|im_start|>
        vocab = getattr(self.tokenizer, 'vocab', None) or {}
        if isinstance(vocab, dict) and '<|im_start|>' in vocab:
            return "chatml"
        # Also check via encode — some tokenizers don't expose vocab dict
        try:
            ids = self.tokenizer.encode('<|im_start|>', add_special_tokens=False)
            if len(ids) == 1:
                return "chatml"
        except Exception:
            pass
        return "chatml"  # safe default

    def _escaper(self):
        """prompt_format.ContentEscaper over this tokenizer's added tokens
        (special ones as control tokens), or the family's known ones."""
        esc = getattr(self, "_escaper_cache", None)
        if esc is None:
            from gaia_engine.prompt_format import ContentEscaper
            control, user = [], []
            try:
                for tok in dict(getattr(self.tokenizer, "added_tokens_decoder", None) or {}).values():
                    text = getattr(tok, "content", None)
                    if isinstance(text, str):
                        (control if getattr(tok, "special", False) is True else user).append(text)
            except Exception:
                control, user = [], []
            if control or user:
                esc = ContentEscaper(control, user)
            else:
                esc = ContentEscaper.for_family("gemma" if self.family == "gemma4" else "chatml")
            self._escaper_cache = esc
        return esc

    def escape(self, content, role: str = "user") -> str:
        """Message text for `role`, with token spellings kept as text."""
        return self._escaper().escape("" if content is None else str(content), role)

    def _escape_content(self, content, role: str):
        if isinstance(content, list):
            return [{**p, "text": self.escape(p.get("text", ""), role)}
                    if isinstance(p, dict) and p.get("type") == "text" else p for p in content]
        return self.escape(content, role)

    def format_message(self, role: str, content: str, raw: bool = False) -> str:
        """Format a single message with role tags. Content is escaped for the
        role (prompt_format.ContentEscaper) unless `raw`: the caller escaped
        its text and added the media tokens itself."""
        from gaia_engine.prompt_format import safe_role
        if not raw:
            content = self.escape(content, role)
        role = safe_role(role)
        if self.family == "gemma4" and self.prompt_format == "stock":
            role = {"assistant": "model", "developer": "system"}.get(role, role)
            return f"<|turn>{role}\n{content}<turn|>"
        if self.family == "gemma4":
            return f"<|turn>{role}<turn|>\n{content}"
        return f"<|im_start|>{role}\n{content}<|im_end|>"

    def format_system(self, content: str) -> str:
        """Format a system message."""
        return self.format_message("system", content)

    def assistant_prefix(self, enable_thinking: bool = True, native_thinking: bool = False) -> str:
        """Return the assistant generation prefix with optional think suppression.

        native_thinking (ChatML) opens the thought for the model, as Qwen's
        Thinking template does: prime_thinking_v1 learned to write <think>
        itself, and when sampling skipped that first token it never thought.
        """
        if self.family == "gemma4" and self.prompt_format == "stock":
            return "<|turn>model\n" + ("" if enable_thinking else "<|channel>thought\n<channel|>")
        if self.family == "gemma4":
            prefix = "<|turn>assistant<turn|>\n"
            if not enable_thinking:
                prefix += "<|think|>\n\n<|think|>\n\n"
            return prefix
        # ChatML
        prefix = "<|im_start|>assistant\n"
        if not enable_thinking and getattr(self, "thinks", True):
            prefix += "<think>\n\n</think>\n\n"
        elif native_thinking:
            prefix += "<think>\n"
        return prefix

    def format_conversation(self, messages: list, enable_thinking: bool = True,
                            add_generation_prompt: bool = True,
                            native_thinking: bool = False) -> str:
        """Format a full conversation (system + user/assistant turns + generation prompt).

        Args:
            messages: List of {"role": ..., "content": ...} dicts
            enable_thinking: Whether to allow model thinking
            add_generation_prompt: Whether to append assistant prefix for generation
        """
        if self.family == "gemma4" and self.prompt_format == "stock":
            from gaia_engine.prompt_format import stock_gemma4
            messages = [{**m, "content": self._escape_content(m.get("content", ""), m.get("role", "user"))}
                        for m in messages]
            return stock_gemma4(messages, enable_thinking=enable_thinking,
                                add_generation_prompt=add_generation_prompt)
        parts = []
        for msg in messages:
            parts.append(self.format_message(msg["role"], msg.get("content", "")))
        if add_generation_prompt:
            parts.append(self.assistant_prefix(enable_thinking, native_thinking))
        return "\n".join(parts)

    @property
    def think_token(self) -> str:
        """Return the thinking token for this model family."""
        if self.family == "gemma4":
            return "<|think|>"
        return "<think>"

    @property
    def eos_token_id(self) -> int:
        """Return the EOS token ID (never hardcoded)."""
        return self.tokenizer.eos_token_id

    @property
    def stop_token_ids(self) -> set:
        """Return all token IDs that should stop generation.

        For Gemma 4, the end-of-turn token (<turn|>) signals the model
        has finished its response. Without this, the model continues
        generating hallucinated multi-turn conversations.
        """
        ids = {self.tokenizer.eos_token_id}
        if self.family == "gemma4":
            eot = getattr(self.tokenizer, 'eot_token', None)
            if eot:
                eot_id = self.tokenizer.convert_tokens_to_ids(eot)
                if eot_id is not None and eot_id != self.tokenizer.unk_token_id:
                    ids.add(eot_id)
        return ids


def _strip_injected_lora(model) -> int:
    """Replace PEFT LoRA wrappers left in `model` by their base layers, and drop
    the peft_config PEFT sets on it. Returns how many layers were unwrapped."""
    count = 0
    for parent in list(model.modules()):
        for child_name, child in list(parent._modules.items()):
            base = getattr(child, "base_layer", None)
            if base is not None and hasattr(child, "lora_A"):
                parent._modules[child_name] = base
                count += 1
    for obj in (model, getattr(model, "model", None)):
        if obj is not None and hasattr(obj, "peft_config"):
            try:
                delattr(obj, "peft_config")
            except AttributeError:
                pass
    return count


class GPUUnavailableError(RuntimeError):
    """Raised when an engine instance expects CUDA but the driver context is
    dead (e.g. a stale context left behind by a host reboot — GAIA_Project-t0f2).

    Deliberately NOT a silent-degrade: once torch.cuda's lazy init has failed
    once in a process, every subsequent torch.cuda.* call (including
    synchronize()/empty_cache() inside migrate_to("cpu")) fails the same way,
    so there is no safe in-process recovery — only a process restart clears
    the wedged context. The point of this exception is purely to fail fast
    with a clear, catchable signal instead of a cryptic multi-frame-deep
    torch RuntimeError, so callers (do_POST, and eventually health checks /
    gaia-doctor) can tell "GPU is dead" apart from an ordinary generation
    error. See GAIA_Project-448j.
    """


# Set once a kernel fails on the GPU (pqpo, 2026-11-06). A device-side assert
# leaves the CUDA context unusable for the life of the process, yet
# torch.cuda.is_available() stays True: health said "ok" while every request
# failed with 500 until someone restarted the container.
_CUDA_WEDGED: Optional[str] = None
_CUDA_FAILURE_RE = re.compile(r"device-side assert|CUDA error|cudaError|illegal memory access", re.IGNORECASE)


def note_cuda_failure(exc: BaseException) -> bool:
    """Whether `exc` is a GPU fault that wedges this process's CUDA context.
    If so it is remembered, health reports it, and the next request fails fast."""
    global _CUDA_WEDGED
    text = f"{type(exc).__name__}: {exc}"
    if type(exc).__name__ != "AcceleratorError" and not _CUDA_FAILURE_RE.search(text):
        return False
    if _CUDA_WEDGED is None:
        _CUDA_WEDGED = text.splitlines()[0][:300]
        logger.error("CUDA context wedged, this worker needs a restart: %s", _CUDA_WEDGED)
    return True


def cuda_health_snapshot(device: str) -> Tuple[bool, str]:
    """Non-raising CUDA health check, for health-check/observability callers
    (GAIA_Project-t0f2) that want to REPORT a dead GPU rather than fail a
    live request. Returns (healthy, detail).

    GAIA_Project-t0f2's original incident showed torch.cuda.is_available()
    itself can raise ("CUDA unknown error... Setting the available devices
    to be zero.") rather than cleanly returning False when the driver
    context is stale — so this wraps the call in try/except rather than
    trusting it to always degrade to a boolean.
    """
    if device != "cuda":
        return True, f"device={device!r} — CUDA not expected"
    if _CUDA_WEDGED:
        return False, f"CUDA context wedged by an earlier GPU fault: {_CUDA_WEDGED}"
    try:
        if torch.cuda.is_available():
            return True, "cuda available"
        return False, "device='cuda' but torch.cuda.is_available() is False"
    except Exception as e:
        return False, f"device='cuda' but torch.cuda.is_available() raised {e.__class__.__name__}: {e}"


def _require_cuda_healthy(device: str) -> None:
    """Fail fast with a clear error if `device` is cuda but CUDA is dead."""
    healthy, detail = cuda_health_snapshot(device)
    if not healthy:
        raise GPUUnavailableError(
            f"{detail}. The CUDA driver context is likely stale (host "
            "reboot, driver reset) — this worker process needs to be "
            "restarted."
        )


# ── KV Prefix Cache ──────────────────────────────────────────────────────────

class PrefixCache:
    """Segmented KV prefix cache with hash-based invalidation."""

    # Path for persistent KV prefix cache — survives restarts, gear shifts, sleep
    _PERSISTENT_CACHE_PATH = os.environ.get(
        "GAIA_KV_PREFIX_PATH", "/shared/kvcache/core/identity_prefix.pt"
    )

    def __init__(self, model, tokenizer, device: str = "cuda",
                 formatter: Optional[ChatFormatter] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = "cuda" if device == "gpu" else device
        self.formatter = formatter or ChatFormatter(tokenizer)
        self.segments = {"identity": "", "tools": "", "world_state": "", "behavioral": ""}
        self._hashes: Dict[str, str] = {}
        self._cached_kv = None
        self._cached_len = 0
        self._hits = 0
        self._misses = 0

    def _hash(self, text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def update_segment(self, name: str, content: str) -> bool:
        h = self._hash(content)
        if self._hashes.get(name) == h:
            return False
        self.segments[name] = content
        self._hashes[name] = h
        self._cached_kv = None  # invalidate
        return True

    def get_kv(self):
        """Return (kv, prefix_len) for the current segments.

        The kv is a private copy: the model appends each request's prompt
        and reply to the cache it is given, in place, so handing out the
        stored object let one request's conversation leak into the next
        (r4p6). Cropping it back afterwards isn't safe because
        sliding-window layers drop tokens they can't restore.
        """
        current_hashes = {k: self._hash(v) for k, v in self.segments.items()}
        if self._cached_kv is not None and current_hashes == self._hashes:
            self._hits += 1
            return copy.deepcopy(self._cached_kv), self._cached_len

        # Recompute
        _require_cuda_healthy(self.device)
        self._misses += 1
        prefix = "\n\n".join(v for v in self.segments.values() if v)
        if not prefix.strip():
            return None, 0

        text = self.formatter.format_system(prefix) + "\n"
        ids = self.tokenizer.encode(text, return_tensors="pt").to(self.device)

        # logits_to_keep=1: this prefix warmup only needs the KV cache, not the
        # logits. Computing logits for every position (seq_len × vocab) is a large
        # tensor that OOMs on a 16GB GPU for long prompts; we only ever read the
        # last-token logit downstream, so compute just that.
        out = self.model(ids, use_cache=True, logits_to_keep=1)
        self._cached_kv = out.past_key_values
        self._cached_len = ids.shape[1]
        self._hashes = current_hashes

        logger.info("KV prefix recomputed (%d tokens, segments: %s)",
                     self._cached_len, list(self._hashes.keys()))

        # Mark prefix as dirty — actual save happens during controlled events
        # (model unload, shutdown, park) via save_persistent_prefix().
        # No background threads, no races.
        self._persistent_prefix_dirty = True

        return copy.deepcopy(self._cached_kv), self._cached_len

    def save_persistent_prefix(self) -> bool:
        """Save KV prefix to disk during a controlled event (unload, shutdown, park).

        Called synchronously when inference is stopped and no races are possible.
        The engine manager calls this BEFORE killing the worker subprocess.

        Returns True if saved successfully.
        """
        if not getattr(self, '_persistent_prefix_dirty', False):
            logger.debug("save_persistent_prefix: not dirty, skipping")
            return False
        if self._cached_kv is None:
            logger.debug("save_persistent_prefix: no KV tensors cached")
            return False

        path = self._PERSISTENT_CACHE_PATH
        logger.info("Saving persistent KV prefix (%d tokens) to %s...",
                     self._cached_len, path)
        try:
            ok = self.save_state(path)
            if ok:
                self._persistent_prefix_dirty = False
                _sz = Path(path).stat().st_size / 1024 / 1024
                logger.info("Persistent KV prefix saved: %.1f MB", _sz)
            return ok
        except Exception as e:
            logger.warning("Persistent KV prefix save failed: %s", e)
            return False

    def invalidate(self):
        self._cached_kv = None
        self._hashes = {}

    def save_state(self, path: str) -> bool:
        """Save KV cache state to disk for cross-device portability.

        Saves the cached prefix KV tensors + segment hashes + text so
        the cache can be restored on a different device (GPU→CPU or CPU→GPU).
        Tensors are saved as CPU float32 for maximum compatibility.
        """
        if self._cached_kv is None:
            logger.debug("PrefixCache.save_state: no cached KV to save")
            return False

        import torch
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert KV tuples to CPU float32 tensors for portability
        # Gemma 4 may have None entries for layers without KV cache
        kv_cpu = []
        for layer_kv in self._cached_kv:
            if layer_kv is None:
                kv_cpu.append(None)
            else:
                layer_tensors = []
                for t in layer_kv:
                    layer_tensors.append(t.detach().cpu().float() if t is not None else None)
                kv_cpu.append(tuple(layer_tensors))

        state = {
            "kv_cache": kv_cpu,
            "prefix_len": self._cached_len,
            "segments": dict(self.segments),
            "hashes": dict(self._hashes),
            "device_saved_from": str(self.device),
        }
        torch.save(state, str(save_path))
        logger.info("PrefixCache saved: %d tokens, %d layers → %s",
                     self._cached_len, len(kv_cpu), path)
        return True

    def load_state(self, path: str) -> bool:
        """Load KV cache state from disk, casting to current device/dtype.

        Restores a previously saved prefix cache, handling GPU↔CPU transitions
        and dtype differences (fp32 on disk → fp16/bf16 on GPU).
        """
        import torch
        save_path = Path(path)
        if not save_path.exists():
            logger.debug("PrefixCache.load_state: file not found: %s", path)
            return False

        state = torch.load(str(save_path), map_location="cpu", weights_only=True)

        # Determine target dtype from the model's parameters
        target_dtype = torch.float32
        try:
            for p in self.model.parameters():
                target_dtype = p.dtype
                break
        except Exception:
            pass

        # Cast KV tensors to target device and dtype (handle None layers)
        kv_restored = []
        for layer_kv in state["kv_cache"]:
            if layer_kv is None:
                kv_restored.append(None)
            else:
                layer_tensors = []
                for t in layer_kv:
                    if t is not None:
                        layer_tensors.append(t.to(device=self.device, dtype=target_dtype))
                    else:
                        layer_tensors.append(None)
                kv_restored.append(tuple(layer_tensors))

        self._cached_kv = tuple(kv_restored)
        self._cached_len = state["prefix_len"]
        self.segments = state.get("segments", self.segments)
        self._hashes = state.get("hashes", {})

        saved_from = state.get("device_saved_from", "unknown")
        logger.info("PrefixCache loaded: %d tokens, %d layers (%s → %s, dtype=%s)",
                     self._cached_len, len(kv_restored), saved_from, self.device, target_dtype)
        return True

    def invalidate(self):
        self._cached_kv = None
        self._hashes = {}

    def stats(self) -> dict:
        return {
            "hits": self._hits, "misses": self._misses,
            "hit_rate": round(self._hits / max(1, self._hits + self._misses), 3),
            "prefix_tokens": self._cached_len,
            "segments": {k: len(v) for k, v in self.segments.items()},
        }


# ── CUDA-graph decode (uapv) ─────────────────────────────────────────────────
#
# One decode step of a 42-layer model is hundreds of small kernels launched from
# Python; with a LoRA adapter, hundreds more. Measured on the RTX 5080: 15 tok/s
# with core_thinking_v1 at ~32% GPU utilisation — launch-bound, not compute-
# bound. Recording the step once as a CUDA graph and replaying it makes it one
# launch: ~65 tok/s, with hidden states still read every step for the polygraph.
#
# A graph replays fixed addresses, so the step may hold no host-side state that
# changes per token. transformers' sliding-window cache layers do (a Python
# position drives their mask offset and roll-over), so every layer here is a
# full-length StaticLayer: keys sit at their true positions and the sliding
# window is enforced by the mask. The decoder builds the decode-step masks
# itself (causal, and causal within the sliding window) into static buffers
# outside the graph: transformers' own mask builders differ across versions and
# 5.17's creates a tensor from a Python scalar on every call, which can't be
# recorded. The per-step state — write pointers, position, masks — is all set
# on-device before each replay. Teacher-forced check against the dynamic
# cache: the graph is bit-exact to the same static cache run eagerly, and that
# differs from the dynamic cache only by bf16 rounding (top-1 99%, KL ~1e-3,
# not growing with position).

GRAPH_DECODE_ENABLED = os.environ.get("GAIA_CUDA_GRAPHS", "1").lower() not in ("0", "false", "no", "off")
# Architectures whose decode step was checked against the dynamic cache
# (teacher-forced logits: top-1 ~99%, KL ~1e-3; temperature-0 output equal).
# Qwen3-VL (Prime, p3on): text-only decode passes explicit positions, so its
# cached multimodal rope_deltas never enter the step. Others keep the
# dynamic-cache loop until checked.
_GRAPH_VERIFIED_MODEL_TYPES = {"gemma4", "gemma4_text", "qwen3_vl", "qwen3_vl_text"}
_GRAPH_MIN_LEN = 2048       # static buffers come in powers of two from here
_GRAPH_START_AHEAD = 1024   # room past the prompt a buffer starts with (7iwd)
SPEED_KEEP = 64             # recent generations whose speed is kept (y9t1)


def _growth_fits(model, gd, needed_len: int) -> bool:
    """Whether a reused decoder can grow to needed_len: the doubling steps
    hold the last buffer and the next at once."""
    limit = _pow2_at_least(needed_len)
    if gd.max_len >= limit:
        return True
    try:
        per_token = _static_kv_bytes_per_token(model.config.get_text_config()) / 2 ** 20
        free_mb = torch.cuda.mem_get_info()[0] / 2 ** 20
    except (RuntimeError, AttributeError):   # no CUDA, or a config without sizes
        return False
    return free_mb >= per_token * (limit + limit // 2 - gd.max_len) + _GRAPH_VRAM_MARGIN_MB


def _pow2_at_least(n: int) -> int:
    length = _GRAPH_MIN_LEN
    while length < n:
        length *= 2
    return length
# xani: shrink after this many requests in a row needing <= 1/ratio of it.
_GRAPH_SHRINK_AFTER = 3
_GRAPH_SHRINK_RATIO = 4
_GRAPH_VRAM_MARGIN_MB = 768  # left free after the buffers (WSL reports OOM as a driver fault)


def _cfg_attr(config, name, default=None):
    """Config attribute, or `default` when absent or refused (transformers
    5.17 raises on a global read of an attribute that varies per layer)."""
    try:
        value = getattr(config, name)
    except Exception:
        return default
    return default if value is None else value


def _static_kv_bytes_per_token(text_config) -> int:
    """KV bytes per token for the layers that own a cache (bf16 K and V).
    Head size can differ per layer (Gemma 4: 256 sliding, 512 full)."""
    types = list(_cfg_attr(text_config, "layer_types", []) or [])
    n_layers = int(_cfg_attr(text_config, "num_hidden_layers", len(types)))
    n_owned = n_layers - int(_cfg_attr(text_config, "num_kv_shared_layers", 0))
    per_layer = _cfg_attr(text_config, "per_layer_config")
    heads = int(_cfg_attr(text_config, "num_key_value_heads", 1))
    head_dim = int(_cfg_attr(text_config, "head_dim", 128))
    global_dim = int(_cfg_attr(text_config, "global_head_dim", head_dim))
    total = 0
    for i in range(n_owned):
        if per_layer is not None:
            layer_heads = int(_cfg_attr(per_layer[i], "num_key_value_heads", heads))
            dim = int(_cfg_attr(per_layer[i], "head_dim", head_dim))
        else:
            layer_heads = heads
            dim = global_dim if (i < len(types) and types[i] == "full_attention") else head_dim
        total += 2 * layer_heads * dim * 2
    return total


class _DecodeOut:
    """What the decode loops read from a step's output on the graph path."""
    __slots__ = ("hidden_states",)

    def __init__(self, hidden_states):
        self.hidden_states = hidden_states


class _GraphDecoder:
    """A static KV cache plus CUDA graphs of the single-token decode step.

    prefill() runs eagerly into the cache (copying any prefix KV in first);
    step() replays the graph for the current key — (active adapter, whether
    hidden states are captured) — recording it on first use. Graphs record
    buffer addresses, not contents, so they all share the one KV buffer. If a
    capture fails, that key decodes eagerly on the same static cache — slower,
    never wrong.
    """

    def __init__(self, model, max_len: int, device, limit: int = 0):
        self.model, self.device = model, device
        # 7iwd: each step attends over the whole buffer, filled or not, so the
        # buffer starts at what the prompt needs and doubles as the reply grows
        # (grow()), up to `limit`. Sized for the longest reply up front, Prime
        # decoded at 13.8 t/s against 41 for the same 3300 tokens.
        self.limit = max(limit, max_len)
        text_config = model.config.get_text_config()
        self.window = int(_cfg_attr(text_config, "sliding_window", 0) or 0)
        layer_types = set(_cfg_attr(text_config, "layer_types", []) or ["full_attention"])
        unknown = layer_types - {"full_attention", "sliding_attention"}
        if unknown or ("sliding_attention" in layer_types and not self.window):
            raise ValueError(f"unsupported attention layer types for graph decode: {sorted(unknown) or layer_types}")
        self._dtype = model.get_output_embeddings().weight.dtype
        self._min = torch.finfo(self._dtype).min
        self._layer_types = layer_types
        self._alloc(max_len)
        self.pos = 0
        self.graphs: dict = {}      # key -> (graph, logits_out, hidden_out)
        self.failed: set = set()    # keys whose capture failed
        self._tok = torch.zeros((1, 1), dtype=torch.long, device=device)
        self._cache_pos = torch.zeros((1,), dtype=torch.long, device=device)
        self._pointers: list = []

    def _alloc(self, max_len: int):
        from transformers import StaticCache
        from transformers.cache_utils import StaticLayer
        self.max_len = max_len
        self.kv = StaticCache(config=self.model.config, max_cache_len=max_len)
        for i, layer in enumerate(self.kv.layers):
            if getattr(layer, "is_sliding", False):
                self.kv.layers[i] = StaticLayer(max_cache_len=max_len)
        self._kv_idx = torch.arange(max_len, device=self.device).view(1, 1, 1, max_len)
        self._masks = {t: torch.zeros((1, 1, 1, max_len), dtype=self._dtype, device=self.device)
                       for t in self._layer_types}

    def grow(self):
        """Double the buffer (up to the limit), keeping what's written. The
        graphs recorded the old buffer's addresses, so they are recorded again
        on the next step (~0.4 s each)."""
        new_len = min(self.limit, self.max_len * 2)
        if new_len <= self.max_len:
            raise RuntimeError(f"static KV cache full ({self.max_len} tokens)")
        old, n = self.kv.layers, self.pos
        self.graphs.clear()
        self._alloc(new_len)
        for was, now in zip(old, self.kv.layers):
            if not getattr(was, "is_initialized", False):
                continue
            now.lazy_initialization(was.keys[:, :, :1], was.values[:, :, :1])
            now.keys[:, :, :n].copy_(was.keys[:, :, :n])
            now.values[:, :, :n].copy_(was.values[:, :, :n])
            now.cumulative_length.fill_(n)
        was = now = old = None
        self._pointers = [layer.cumulative_length for layer in self.kv.layers if getattr(layer, "is_initialized", False)]
        gc.collect()
        torch.cuda.empty_cache()
        logger.info("CUDA-graph decoder: grew static KV to %d tokens at position %d", new_len, n)

    def drop_graphs(self):
        """Forget recorded graphs (the model's modules or weights changed)."""
        self.graphs.clear()
        self.failed.clear()

    def _set_pos(self, pos: int):
        """Point the next step at `pos`: cache slot, rotary position, masks."""
        self._cache_pos.fill_(pos)
        for p in self._pointers:
            p.fill_(pos)
        visible = self._kv_idx <= pos
        for layer_type, mask in self._masks.items():
            allowed = visible & (self._kv_idx > pos - self.window) if layer_type == "sliding_attention" else visible
            mask.fill_(self._min).masked_fill_(allowed, 0.0)

    def _copy_prefix(self, prefix_kv, prefix_len: int):
        """Place a dynamic prefix cache's keys/values at their true positions.
        Sliding layers of a dynamic cache keep only the last window of tokens;
        the earlier slots stay unfilled, and the sliding mask never reads them."""
        for i, dyn in enumerate(getattr(prefix_kv, "layers", [])):
            keys, values = getattr(dyn, "keys", None), getattr(dyn, "values", None)
            if keys is None or not hasattr(keys, "shape") or keys.numel() == 0:
                continue
            layer = self.kv.layers[i]
            if not layer.is_initialized:
                layer.lazy_initialization(keys[:, :, :1], values[:, :, :1])
            n = keys.shape[-2]
            layer.keys[:, :, prefix_len - n:prefix_len].copy_(keys)
            layer.values[:, :, prefix_len - n:prefix_len].copy_(values)
            layer.cumulative_length.fill_(prefix_len)

    def prefill(self, input_ids, prefix_kv=None, prefix_len: int = 0):
        """Eager prompt forward into the static cache; returns last-position logits."""
        if prefix_kv is not None and prefix_len:
            self._copy_prefix(prefix_kv, prefix_len)
        else:
            prefix_len = 0
            for layer in self.kv.layers:
                if getattr(layer, "is_initialized", False):
                    layer.cumulative_length.fill_(0)
        n = input_ids.shape[1]
        out = self.model(input_ids, past_key_values=self.kv, use_cache=True, logits_to_keep=1,
                         cache_position=torch.arange(prefix_len, prefix_len + n, device=self.device))
        self.pos = prefix_len + n
        self._pointers = [layer.cumulative_length for layer in self.kv.layers if getattr(layer, "is_initialized", False)]
        return out.logits[:, -1, :]

    def _forward(self, hidden: bool):
        # Gemma 4 takes a {layer type: mask} mapping; single-type models
        # (Qwen3-VL) take one 4-D mask, which transformers uses as given.
        masks = self._masks if len(self._masks) > 1 else next(iter(self._masks.values()))
        out = self.model(self._tok, past_key_values=self.kv, use_cache=True, attention_mask=masks,
                         cache_position=self._cache_pos, position_ids=self._cache_pos.view(1, 1),
                         output_hidden_states=hidden)
        return out.logits[:, -1, :], (out.hidden_states if hidden else None)

    def _capture(self, key):
        # Warm up on a side stream (allocator + lazy init), then record. Warm-up
        # writes the real slot `pos` with the real token, which replay rewrites
        # identically.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        hidden = key[1]
        with torch.cuda.stream(side):
            for _ in range(2):
                self._set_pos(self.pos)
                self._forward(hidden)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        self._set_pos(self.pos)
        with torch.cuda.graph(graph):
            logits_out, hidden_out = self._forward(hidden)
        self.graphs[key] = (graph, logits_out, hidden_out)
        logger.info("CUDA-graph decode step recorded for %s (static KV %d tokens); VRAM %s",
                    key, self.max_len, _vram_breakdown("cuda"))

    def step(self, next_id, key):
        """Feed one token; returns (logits [1, vocab], hidden_states or None).
        `key` is (active adapter, capture hidden states)."""
        if self.pos >= self.max_len:
            self.grow()
        self._tok.copy_(next_id.view(1, 1))
        if key not in self.graphs and key not in self.failed:
            try:
                self._capture(key)
            except Exception as e:
                # This request finishes eagerly on the static cache; later ones
                # with this key go back to the dynamic cache, which is faster
                # than eager attention over the whole static buffer.
                self.failed.add(key)
                logger.warning("CUDA-graph capture failed for %s; using the dynamic cache for it from now on: %s",
                               key, e, exc_info=True)
        self._set_pos(self.pos)
        if key in self.graphs:
            graph, logits_out, hidden_out = self.graphs[key]
            graph.replay()
            logits, hidden = logits_out.clone(), hidden_out
        else:
            logits, hidden = self._forward(key[1])
        self.pos += 1
        return logits, hidden


_VRAM_CACHE_KEEP_MB = 256  # allocator cache worth keeping between requests


def _release_cached_vram(device: str) -> None:
    """Return allocator cache to the driver after a request. Cached blocks are
    invisible to every other GPU process and to our own free-memory checks,
    and reallocating them costs far less than the graph decode that a full GPU
    forces us to skip."""
    if device != "cuda":
        return
    try:
        if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > _VRAM_CACHE_KEEP_MB * 2 ** 20:
            torch.cuda.empty_cache()
    except Exception as e:  # a dead GPU surfaces on the next request, not here
        logger.debug("VRAM cache release skipped: %s", e)


def _vram_breakdown(device: str) -> Optional[Dict[str, int]]:
    """This process's GPU memory in MB. Allocated is what live tensors use;
    reserved also counts allocator cache and CUDA-graph pools; device_used is
    the whole GPU, every process included."""
    if device != "cuda":
        return None
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_mb": torch.cuda.memory_allocated() // 2 ** 20,
        "reserved_mb": torch.cuda.memory_reserved() // 2 ** 20,
        "peak_allocated_mb": torch.cuda.max_memory_allocated() // 2 ** 20,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() // 2 ** 20,
        "device_used_mb": (total - free) // 2 ** 20,
    }


# ── GAIA Engine ──────────────────────────────────────────────────────────────


def always_bos(tokenizer) -> bool:
    """Make `tokenizer` add <bos> whenever it adds special tokens (f8x8).

    Gemma 4 12B's tokenizer ships with add_bos_token False while E4B's, the
    GGUF (gaia_cpp) path and Google's chat template all start with <bos>, so
    the torch text path sent none and the media paths did. One rule: every
    prompt starts with <bos>. Calls with add_special_tokens=False (continuation
    pieces) are unchanged. A tokenizer with no <bos> (Qwen) is left alone.
    Returns True when it changed the tokenizer."""
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if not getattr(tokenizer, "bos_token", None) or bos_id is None:
        return False
    try:
        if tokenizer.encode("x")[:1] == [bos_id]:
            return False
        tokenizer.add_bos_token = True
        return tokenizer.encode("x")[:1] == [bos_id]
    except Exception:
        return False


from gaia_engine.thinking import (  # noqa: E402  (shared with the gaia_cpp path)
    BUDGET_CLOSE_LINE, BUDGET_CLOSE_TEXT,
    budget_close_text as _budget_close_text,
    thinking_budget as _thinking_budget,
    thinking_close_text as _thinking_close_text,
)


def _budget_close_ids(tokenizer, close_id, line: str = "") -> list:
    """Token ids of the closing text, or just [close_id] when they can't be
    had or don't contain the closing marker. [] when there is no marker."""
    if close_id is None or close_id < 0:
        return []
    try:
        ids = list(tokenizer.encode(_budget_close_text(line), add_special_tokens=False))
    except Exception:
        ids = []
    return ids if close_id in ids else [close_id]


def _close_thought_at_budget(next_id, generated, budget, thinking, close_ids, state):
    """A thought that has used its budget is closed: from that token on, the
    engine writes `close_ids` (ending in the closing marker) in place of the
    model's picks, so the rest of max_tokens is the answer's. `thinking` is
    True while a native thought is open; `state` is per request. Budget 0 =
    no cap."""
    queue = state.get("queue")
    if queue:
        return torch.full_like(next_id, queue.pop(0))
    if (budget and thinking and close_ids and not state.get("closed")
            and len(generated) >= budget):
        state["closed"] = True
        state["queue"] = list(close_ids[1:])
        return torch.full_like(next_id, close_ids[0])
    return next_id


_REP_WINDOW = 256  # generated tokens the repetition penalty looks back over


def _apply_repetition_penalty(logits, window: set, penalty: float):
    """HF-style two-sided rescaling of the logits of recently generated
    tokens (>1.0 discourages repeating them), before temperature/top_p."""
    if penalty != 1.0 and window:
        idx = torch.tensor(list(window), device=logits.device, dtype=torch.long)
        rep = logits[0, idx]
        logits[0, idx] = torch.where(rep > 0, rep / penalty, rep * penalty)
    return logits


def _slide_repetition_window(window: set, generated: list, token: int) -> None:
    """Add the new token; drop the one leaving the window unless it recurs."""
    window.add(token)
    if len(generated) > _REP_WINDOW:
        evicted = generated[-_REP_WINDOW - 1]
        if evicted not in generated[-_REP_WINDOW:]:
            window.discard(evicted)


def _repetition_penalty(body: dict) -> float:
    """A request's repetition penalty: repetition_penalty, else OpenAI's
    frequency_penalty mapped onto it (>0 → >1), else 1.1."""
    rep = body.get("repetition_penalty")
    if rep is None:
        freq = body.get("frequency_penalty", 0.0)
        try:
            rep = 1.0 + max(0.0, float(freq)) * 0.1 if freq else 1.1
        except (TypeError, ValueError):
            rep = 1.1
    try:
        return float(rep)
    except (TypeError, ValueError):
        return 1.1


class GAIAEngine:
    """The GAIA Inference Engine — self-aware inference for a sovereign AI.

    Combines optimized generation with introspection capabilities that
    no general-purpose inference server provides.
    """

    def __init__(self, model_path: str, device: str = "cuda",
                 dtype=torch.bfloat16, compile_mode: str = "reduce-overhead",
                 prompt_format: str = "house"):
        self.model_path = model_path
        self.prompt_format = prompt_format
        # Normalize device: orchestrator uses "gpu", PyTorch needs "cuda"
        if device == "gpu":
            device = "cuda"
        self.device = device
        self.dtype = dtype
        self._lock = threading.Lock()
        self._request_count = 0
        self._total_tokens = 0
        self._speeds: "collections.deque" = collections.deque(maxlen=SPEED_KEEP)
        self._started_at = time.time()

        logger.info("GAIA Engine initializing: %s on %s", model_path, device)
        start = time.time()

        # Detect if model is multimodal (vision-language)
        import json as _json
        _config_path = os.path.join(model_path, "config.json")
        _model_config = {}
        try:
            with open(_config_path) as f:
                _model_config = _json.load(f)
        except Exception:
            pass
        self.has_vision = "vision_config" in _model_config or \
            "VL" in str(_model_config.get("architectures", "")) or \
            "ConditionalGeneration" in str(_model_config.get("architectures", ""))
        # Allow disabling vision to save VRAM (skip vision tower loading)
        if os.environ.get("GAIA_ENGINE_DISABLE_VISION", "").lower() in ("1", "true"):
            self.has_vision = False
            logger.info("Vision disabled via GAIA_ENGINE_DISABLE_VISION")

        # A model directory's own code runs only from under the model roots.
        _remote_code = _guard.allow_remote_code(model_path)

        # Load tokenizer / processor
        if self.has_vision:
            try:
                from transformers import AutoProcessor
                self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=_remote_code)
                self.tokenizer = self.processor.tokenizer
                logger.info("Vision-language model detected — processor loaded")
            except Exception as e:
                logger.warning("Failed to load VL processor, falling back to tokenizer: %s", e)
                self.has_vision = False
                self.processor = None
                self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=_remote_code)
        else:
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=_remote_code)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if always_bos(self.tokenizer):
            logger.info("Tokenizer set to add <bos> (it didn't by default)")

        # Check if model is pre-quantized (AWQ/GPTQ) — these load directly
        # via transformers integration, no manual quantization needed
        is_prequantized = False
        saved_nf4 = False  # weights already NF4: load as they are, no quantizing
        try:
            import json as _json
            config_path = Path(model_path) / "config.json"
            if config_path.exists():
                cfg = _json.loads(config_path.read_text())
                quant_cfg = cfg.get("quantization_config", {})
                quant_method = quant_cfg.get("quant_method", "")
                saved_nf4 = quant_method == "bitsandbytes" and quant_cfg.get("bnb_4bit_quant_type") == "nf4"
                if quant_method in ("awq", "gptq"):
                    is_prequantized = True
                    logger.info("Detected pre-quantized model (%s) — loading directly", quant_method)
                    # Import gptqmodel to register transformers backend
                    if quant_method == "gptq":
                        try:
                            import gptqmodel  # noqa: F401 — registers GPTQ backend
                            logger.info("gptqmodel backend registered for GPTQ loading")
                        except ImportError:
                            logger.warning("gptqmodel not installed — GPTQ loading may fail")
        except Exception:
            pass

        # Detect MoE architecture — use expert offloading for large MoE on GPU
        self._expert_cache = None
        _moe_loaded = False
        try:
            from gaia_engine.moe_offload import is_moe_model
            _is_moe = is_moe_model(_model_config)
        except ImportError:
            _is_moe = False
        if _is_moe and device == "cuda":
            _disable = os.environ.get("GAIA_ENGINE_MOE_OFFLOAD", "").lower() == "false"
            if not _disable:
                num_experts = _model_config.get("text_config", _model_config).get("num_experts", 0)
                logger.info("MoE detected (%d experts) — loading with expert offloading", num_experts)
                from gaia_engine.moe_offload import load_moe_offloaded
                max_cached = int(os.environ.get("GAIA_ENGINE_EXPERT_CACHE", "16"))
                self.model, self._expert_cache = load_moe_offloaded(
                    model_path, device=device, max_cached_experts=max_cached,
                    use_nf4=True,
                )
                _moe_loaded = True

        # Estimate model size BEFORE loading to decide quantization strategy
        # (skip if already loaded via MoE offloading path above)
        use_nf4 = saved_nf4 or os.environ.get("GAIA_ENGINE_QUANTIZE", "").lower() == "nf4"
        if _moe_loaded:
            use_nf4 = True  # MoE path already used NF4
        elif use_nf4:
            logger.info("NF4 quantization forced via GAIA_ENGINE_QUANTIZE=nf4")
        if not use_nf4 and not _moe_loaded and device == "cuda" and torch.cuda.is_available() and not is_prequantized:
            try:
                import json as _json
                config_path = Path(model_path) / "config.json"
                if config_path.exists():
                    cfg = _json.loads(config_path.read_text())
                    # Estimate bf16 size: 2 bytes per param
                    num_params = cfg.get("num_parameters", 0)
                    if not num_params:
                        # Estimate from hidden_size * num_layers * ~12 (typical ratio)
                        h = cfg.get("hidden_size", 0)
                        n = cfg.get("num_hidden_layers", 0)
                        num_params = h * h * n * 12 if h and n else 0
                    est_size_mb = num_params * 2 / (1024**2)  # bf16 = 2 bytes
                    gpu_free_mb = torch.cuda.mem_get_info()[0] / (1024**2)
                    # Need 40% headroom for generation (KV cache, attention, activations)
                    if est_size_mb > gpu_free_mb * 0.6:
                        logger.info("Model estimated at %.0fMB, GPU has %.0fMB free — using NF4 quantization",
                                    est_size_mb, gpu_free_mb)
                        use_nf4 = True
            except Exception as e:
                logger.debug("Size estimation failed: %s — loading normally", e)

        # Load model — use NF4 if needed, otherwise bf16
        # (skip entirely if MoE offloading already loaded the model)
        if use_nf4 and not _moe_loaded:
            try:
                import bitsandbytes as bnb
                from transformers import BitsAndBytesConfig
                # Skip NF4 on vision/audio towers. For Gemma 4, this is
                # mandatory (Gemma4ClippableLinear native QAT vs bnb NF4
                # double-quant causes an assert in the forward pass).
                # For Qwen3-VL (and other VL families), the vision tower
                # is small relative to the LM and benefits from bf16
                # precision for image-token features — same convention.
                skip_modules = ["lm_head"]
                if self.has_vision:
                    skip_modules.extend([
                        # Gemma 4 names
                        "vision_tower", "audio_tower", "embed_vision", "embed_audio",
                        # Gemma 4 12B unified (encoder-free): patches -> features (2026-11-07)
                        "vision_embedder",
                        # Qwen3-VL / Qwen2-VL names
                        "visual", "vision_model",
                    ])
                nf4_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    llm_int8_skip_modules=skip_modules,
                )
                # NF4 direct to GPU — quantization happens during loading.
                # Use "eager" attention for Gemma 4 — "sdpa" triggers
                # normal_kernel_cuda errors with Gemma4ClippableLinear layers.
                # device_map={"": 0} forces every weight onto cuda:0. If GPU
                # lacks capacity, raises rather than silently CPU-offloading
                # (which produced mixed-device crashes on PILOT1 and Core 2.1).
                #
                # Auto-class selection (2026-05-16): some VL architectures
                # (e.g. Qwen3VLForConditionalGeneration) are not registered
                # under AutoModelForCausalLM. When has_vision is True, prefer
                # AutoModelForImageTextToText which covers both the
                # Conditional-Generation VL pattern and the
                # Image-Text-to-Text decoder pattern.
                logger.info("Loading NF4 directly to GPU (skip=%s)...", skip_modules)
                _nf4_kwargs = dict(
                    trust_remote_code=_remote_code,
                    quantization_config=nf4_config,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                    attn_implementation=_nf4_attention(model_path),
                )
                if saved_nf4:
                    # Bit-identical to quantizing on load, in about 4 s against 40.
                    logger.info("Loading saved NF4 weights as they are")
                    del _nf4_kwargs["quantization_config"]
                _loaded = False
                if self.has_vision:
                    try:
                        from transformers import AutoModelForImageTextToText
                        self.model = AutoModelForImageTextToText.from_pretrained(
                            model_path, **_nf4_kwargs)
                        _loaded = True
                        logger.info("NF4 + AutoModelForImageTextToText load succeeded")
                    except Exception as _vl_err:
                        logger.warning(
                            "NF4 VL load via AutoModelForImageTextToText failed "
                            "(%s) — falling back to AutoModelForCausalLM", _vl_err)
                if not _loaded:
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_path, **_nf4_kwargs)
                torch.cuda.empty_cache()
                quant_mb = torch.cuda.memory_allocated() / (1024**2)
                logger.info("NF4 model loaded: %.0fMB on GPU (CPU-first)", quant_mb)
            except Exception as e:
                logger.warning("NF4 load failed (%s) — falling back to bf16", e)
                use_nf4 = False

        if not use_nf4 and not _moe_loaded:
            if self.has_vision:
                from transformers import AutoModelForImageTextToText
                try:
                    self.model = AutoModelForImageTextToText.from_pretrained(
                        model_path, trust_remote_code=_remote_code, dtype=dtype,
                        attn_implementation="sdpa",
                    )
                    logger.info("Loaded as vision-language model")
                except Exception:
                    from transformers import AutoModel
                    self.model = AutoModel.from_pretrained(
                        model_path, trust_remote_code=_remote_code, dtype=dtype,
                        attn_implementation="sdpa",
                    )
                    logger.info("Loaded as generic model")
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path, trust_remote_code=_remote_code, dtype=dtype,
                    attn_implementation="sdpa",
                )

        # Move bf16 model to GPU (skip if NF4 or MoE offloading already handled placement)
        if device == "cuda" and torch.cuda.is_available() and not use_nf4 and not _moe_loaded:
            self.model = self.model.to("cuda")
        if not _moe_loaded:
            self.model.eval()

        # Detach vision tower if disabled — frees ~5GB VRAM on multimodal models
        if not self.has_vision and hasattr(self.model, "model"):
            _inner = self.model.model if hasattr(self.model.model, "vision_tower") else self.model
            if hasattr(_inner, "vision_tower") and _inner.vision_tower is not None:
                del _inner.vision_tower
                _inner.vision_tower = None
                if hasattr(_inner, "embed_vision"):
                    del _inner.embed_vision
                    _inner.embed_vision = None
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                    _freed_mb = torch.cuda.memory_allocated() / (1024**2)
                    logger.info("Vision tower detached (VRAM now: %.0fMB)", _freed_mb)

        # Audio tower dequant: BitsAndBytesConfig.llm_int8_skip_modules
        # contract should keep audio_tower in bf16, but in practice the
        # substring matcher fails on the nested Gemma4ClippableLinear's
        # `.linear` submodules so they get quantized to NF4 / Params4bit
        # / uint8. The audio encoder layers
        # (Gemma4AudioFeedForward / Gemma4AudioLightConv1d / Gemma4AudioLayer)
        # all read `weight.dtype` via torch.finfo() in their forward, which
        # raises TypeError on uint8. Dequantize in-place to bf16 nn.Linear
        # so audio inference works. No-op if model was loaded in bf16.
        # The 12B unified model has no audio_tower, only embed_audio, which this
        # used to skip and leave in NF4 (2026-11-07).
        if use_nf4 and hasattr(self.model, "model") and (
                getattr(self.model.model, "audio_tower", None) is not None
                or getattr(self.model.model, "embed_audio", None) is not None):
            try:
                import bitsandbytes as _bnb
                import bitsandbytes.functional as _bnb_f
                import torch.nn as _nn

                # Also dequant embed_audio (the audio projector) — same nested
                # skip_modules failure as embed_vision (GAIA_Project-5fh/m0b);
                # the original audio fix covered audio_tower but missed the
                # projector, leaving audio features partially corrupted.
                to_replace = []
                for name, mod in self.model.named_modules():
                    if "audio_tower" not in name and "embed_audio" not in name:
                        continue
                    for an, ch in list(mod.named_children()):
                        if isinstance(ch, _bnb.nn.Linear4bit):
                            to_replace.append((mod, an, ch))

                if to_replace:
                    logger.info("Audio tower NF4 dequant: %d Linear4bit modules → bf16 (workaround for skip_modules)", len(to_replace))
                    for parent, an, lin4 in to_replace:
                        weight_gpu = lin4.weight.data
                        qstate = lin4.weight.quant_state
                        if weight_gpu.device.type != "cuda":
                            weight_gpu = weight_gpu.cuda()
                        dequant_gpu = _bnb_f.dequantize_4bit(weight_gpu, qstate)
                        new_linear = _nn.Linear(
                            lin4.in_features, lin4.out_features,
                            bias=lin4.bias is not None,
                            dtype=torch.bfloat16, device="cuda",
                        )
                        with torch.no_grad():
                            new_linear.weight.copy_(dequant_gpu.to(torch.bfloat16))
                            if lin4.bias is not None:
                                new_linear.bias.copy_(lin4.bias.detach().to(torch.bfloat16))
                        setattr(parent, an, new_linear)
                        del lin4, dequant_gpu
                    gc.collect()
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    _vram_mb = torch.cuda.memory_allocated() / (1024**2) if device == "cuda" else 0
                    logger.info("Audio tower dequant complete (VRAM now: %.0fMB)", _vram_mb)
            except Exception as _audio_dq_err:
                logger.warning("Audio tower dequant failed (audio inference may break): %s", _audio_dq_err)

        # Vision tower dequant: SAME skip_modules nested-submodule failure as
        # audio (GAIA_Project-5fh). vision_tower's nested Linear4bit get
        # NF4-quantized despite the skip list, corrupting image features into
        # noise — the model "sees" gray/garbage and cannot ground on the image.
        # This was THE root cause of every Core 2.x vision-grounding failure
        # (base+LoRA hid it by ignoring vision; the -it instruct model exposed
        # it by trying to describe the garbage). Dequantize vision_tower +
        # embed_vision to bf16 so grounding works. No-op when loaded in bf16.
        if use_nf4 and getattr(self, "has_vision", False) and hasattr(self.model, "model"):
            try:
                import bitsandbytes as _bnb
                import bitsandbytes.functional as _bnb_f
                import torch.nn as _nn

                to_replace = []
                for name, mod in self.model.named_modules():
                    if "vision_tower" not in name and "embed_vision" not in name and "vision_embedder" not in name:
                        continue
                    for an, ch in list(mod.named_children()):
                        if isinstance(ch, _bnb.nn.Linear4bit):
                            to_replace.append((mod, an, ch))

                if to_replace:
                    logger.info("Vision tower NF4 dequant: %d Linear4bit modules → bf16 (workaround for skip_modules; GAIA_Project-5fh)", len(to_replace))
                    for parent, an, lin4 in to_replace:
                        weight_gpu = lin4.weight.data
                        qstate = lin4.weight.quant_state
                        if weight_gpu.device.type != "cuda":
                            weight_gpu = weight_gpu.cuda()
                        dequant_gpu = _bnb_f.dequantize_4bit(weight_gpu, qstate)
                        new_linear = _nn.Linear(
                            lin4.in_features, lin4.out_features,
                            bias=lin4.bias is not None,
                            dtype=torch.bfloat16, device="cuda",
                        )
                        with torch.no_grad():
                            new_linear.weight.copy_(dequant_gpu.to(torch.bfloat16))
                            if lin4.bias is not None:
                                new_linear.bias.copy_(lin4.bias.detach().to(torch.bfloat16))
                        setattr(parent, an, new_linear)
                        del lin4, dequant_gpu
                    gc.collect()
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    _vram_mb = torch.cuda.memory_allocated() / (1024**2) if device == "cuda" else 0
                    logger.info("Vision tower dequant complete (VRAM now: %.0fMB)", _vram_mb)
            except Exception as _vision_dq_err:
                logger.warning("Vision tower dequant failed (vision grounding may break): %s", _vision_dq_err)

        # Compile for speed — disable CUDA graphs to avoid conflicts
        # with dynamic KV cache sizes in autoregressive generation
        # Skip for MoE offloaded models — torch.compile doesn't support split device maps
        if compile_mode != "none" and device == "cuda" and not _moe_loaded:
            try:
                torch._dynamo.config.suppress_errors = True
                self.model = torch.compile(
                    self.model, mode=compile_mode, fullgraph=False,
                    options={"triton.cudagraphs": False},
                )
                logger.info("Model compiled (mode=%s, cudagraphs=off)", compile_mode)
            except Exception as e:
                logger.warning("torch.compile failed: %s", e)

        # Enable optimized attention
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        except Exception:
            pass

        # Initialize subsystems
        self.formatter = ChatFormatter(self.tokenizer, getattr(self, "prompt_format", "house"))
        self.prefix_cache = PrefixCache(self.model, self.tokenizer, device,
                                        formatter=self.formatter)

        # The "behavioral" segment is the consumer's to fill (POST /cache/update,
        # e.g. gaia-core's Samvega fold). The engine used to seed it from
        # /knowledge/system_reference/behavioral_cache.json, which put six fixed
        # few-shots into the system prompt of every full-mode request: "How are
        # you feeling?" got "What's the current system health?", Arthur turns
        # got the Lewis Carroll riddle (GAIA_Project-8xr4.24).

        # ── Persistent KV Prefix: load from disk if available ──
        # Avoids reprocessing the system prompt on every restart.
        # The first request computes the prefix and auto-saves it.
        # Subsequent boots load the saved tensors (~50ms vs ~1s recompute).
        try:
            if self.prefix_cache.load_state(PrefixCache._PERSISTENT_CACHE_PATH):
                logger.info("KV prefix restored from disk — skipping system prompt recompute")
            else:
                logger.info("No persistent KV prefix found — will compute on first request and save")
        except Exception as _kv_load_exc:
            logger.debug("Persistent KV prefix load failed: %s", _kv_load_exc)

        self.monitor = ActivationMonitor()
        self.thoughts = ThoughtManager()
        self._sae_atlas = None
        self._sae_labels: Dict[int, Dict[int, str]] = {}  # {layer_idx: {feature_idx: label}}

        # SAE target layers — only extract these from hidden_states to save memory
        # Default: every _SAE_SAMPLE_RATE-th layer plus first and last
        _num_layers = getattr(self.model.config, 'num_hidden_layers',
                              getattr(getattr(self.model.config, 'text_config', None), 'num_hidden_layers', 32))
        self._sae_target_layers = set(
            [0] + list(range(_SAE_SAMPLE_RATE, _num_layers - 1, _SAE_SAMPLE_RATE)) + [_num_layers - 1]
        )
        logger.info("SAE target layers: %s (sample_rate=%d, stream_every_n=%d)",
                     sorted(self._sae_target_layers), _SAE_SAMPLE_RATE, _SAE_STREAM_EVERY_N)

        # Initialize dynamic awareness
        from gaia_engine.config import AWARENESS_ENABLED
        try:
            if not AWARENESS_ENABLED:
                raise RuntimeError("off for this tier (GAIA_ENGINE_AWARENESS=0)")
            from gaia_engine.awareness import AwarenessManager
            self.awareness = AwarenessManager()
            logger.info("Dynamic awareness initialized (%d packages)", len(self.awareness.packages))
        except Exception as e:
            logger.warning("Awareness system not available: %s", e)
            self.awareness = None

        # ── Dynamic LoRA Adapter Support ──
        # The base model stays in GPU memory. Adapters overlay on top via PEFT.
        # Switch adapters per-request without reloading the base model.
        self._base_model = self.model  # Keep reference to unwrapped base
        self._adapters: Dict[str, str] = {}  # name → path
        self._active_adapter: Optional[str] = None
        self._peft_model = None  # PeftModel wrapper (created on first adapter load)

        elapsed = time.time() - start
        mem_mb = torch.cuda.memory_allocated() // (1024 * 1024) if device == "cuda" else 0
        if _SAE_ATLAS_PATH and self.device == "cuda":
            self.load_sae_atlas(_SAE_ATLAS_PATH, _SAE_ATLAS_LAYERS)
        logger.info("GAIA Engine ready in %.1fs (VRAM: %dMB)", elapsed, mem_mb)

    # ── Adapter Management ───────────────────────────────────────────

    def load_adapter(self, name: str, path: str) -> Dict:
        """Load a LoRA adapter and register it for use.

        The first adapter loaded wraps the base model with PeftModel.
        Subsequent adapters are added to the same PeftModel.

        For Gemma 4 models: unwraps Gemma4ClippableLinear → Linear4bit
        before PEFT wraps it, since PEFT doesn't recognize Clippable.
        """
        try:
            from peft import PeftModel
        except ImportError:
            return {"ok": False, "error": "peft not installed"}

        with self._lock:
            try:
                # Unwrap Gemma4ClippableLinear layers (PEFT can't target them)
                _unwrap_count = 0
                for _name, module in self._base_model.named_modules():
                    for attr_name in list(vars(module).keys()):
                        child = getattr(module, attr_name, None)
                        if child is not None and type(child).__name__ == "Gemma4ClippableLinear":
                            inner = getattr(child, "linear", None)
                            if inner is not None:
                                setattr(module, attr_name, inner)
                                _unwrap_count += 1
                    children_to_replace = {}
                    for child_name, child in module._modules.items():
                        if type(child).__name__ == "Gemma4ClippableLinear":
                            inner = getattr(child, "linear", None)
                            if inner is not None:
                                children_to_replace[child_name] = inner
                    for child_name, inner in children_to_replace.items():
                        module._modules[child_name] = inner
                        _unwrap_count += 1
                if _unwrap_count > 0:
                    logger.info("Unwrapped %d Gemma4ClippableLinear → Linear4bit for PEFT compat", _unwrap_count)

                if self._peft_model is None:
                    # First adapter — wrap base model
                    logger.info("Loading first adapter '%s' from %s", name, path)
                    self._peft_model = PeftModel.from_pretrained(
                        self._base_model, path, adapter_name=name,
                    )
                    self._peft_model.eval()
                    self.model = self._peft_model
                else:
                    # Additional adapter — add to existing PeftModel
                    logger.info("Loading additional adapter '%s' from %s", name, path)
                    self._peft_model.load_adapter(path, adapter_name=name)
                self._drop_decode_graphs()

                self._adapters[name] = path
                mem_mb = torch.cuda.memory_allocated() // (1024 * 1024) if self.device == "cuda" else 0
                logger.info("Adapter '%s' loaded (%dMB VRAM)", name, mem_mb)
                return {"ok": True, "adapter": name, "vram_mb": mem_mb,
                        "loaded_adapters": list(self._adapters.keys())}
            except Exception as e:
                logger.exception("Failed to load adapter '%s'", name)
                if self._peft_model is None:
                    # pqpo: from_pretrained injects LoRA layers into the base
                    # model before loading weights. A mismatched adapter (one
                    # trained for another model) fails after that, and the
                    # half-built layers stayed: the next generation sampled
                    # from inf/nan and wedged CUDA. Put the base model back.
                    stripped = _strip_injected_lora(self._base_model)
                    self.model = self._base_model
                    self._drop_decode_graphs()
                    if stripped:
                        logger.warning("Removed %d half-loaded LoRA layers after the failed load", stripped)
                return {"ok": False, "error": str(e)}

    def unload_adapter(self, name: str) -> Dict:
        """Unload a specific adapter."""
        if name not in self._adapters:
            return {"ok": False, "error": f"adapter '{name}' not loaded"}

        with self._lock:
            try:
                if self._active_adapter == name:
                    self.set_active_adapter(None)
                if self._peft_model is not None:
                    self._peft_model.delete_adapter(name)
                self._drop_decode_graphs()
                del self._adapters[name]

                # If no adapters left, unwrap back to base model
                if not self._adapters and self._peft_model is not None:
                    self.model = self._base_model
                    self._peft_model = None

                logger.info("Adapter '%s' unloaded", name)
                return {"ok": True, "remaining_adapters": list(self._adapters.keys())}
            except Exception as e:
                logger.exception("Failed to unload adapter '%s'", name)
                return {"ok": False, "error": str(e)}

    # ── CUDA-graph decode (uapv) ─────────────────────────────────────────

    def _graph_decoder_for(self, needed_len: int, key=None, start_len: int = 0):
        """The static-KV / CUDA-graph decoder for a text request, or None to use
        the dynamic-cache loop. Reused across requests; grown when a request
        needs more room; skipped when VRAM is short or when recording a graph
        for `key` (active adapter, hidden states) failed.

        `needed_len` is the longest the request can get (prompt + max_tokens);
        `start_len`, when given, is what it needs at first (prompt + a little):
        the buffer starts there and doubles during the reply up to needed_len
        (7iwd), if VRAM allows growing that far; otherwise it is sized for
        needed_len at once, as before."""
        start = min(start_len, needed_len) if start_len else needed_len
        if not GRAPH_DECODE_ENABLED or self.device != "cuda" or getattr(self, "_graph_disabled", False):
            return None
        if getattr(self.model.config, "model_type", None) not in _GRAPH_VERIFIED_MODEL_TYPES:
            return None
        gd = getattr(self, "_graph_decoder", None)
        if gd is not None and key in gd.failed:
            return None
        # dpsl: a request that can grow starts small every time: a buffer one
        # long reply grew to 16K was reused at 16K by the next, which ran at
        # 14 t/s (32 at 4K); growing back costs ~0.25 s a doubling.
        if (gd is not None and start_len and gd.max_len > _pow2_at_least(start)
                and _growth_fits(self.model, gd, needed_len)):
            logger.info("CUDA-graph decoder: back to %d tokens from %d for a request that can grow",
                        _pow2_at_least(start), gd.max_len)
            self._graph_small_streak = 0
            self._drop_graph_decoder()
            gd = None
        if gd is not None and gd.model is self.model and gd.max_len >= start and _growth_fits(self.model, gd, needed_len):
            # xani: each decode step costs in proportion to the static KV, and
            # it only grew: one 9K prompt left Prime at 14 t/s (47 at 2048)
            # until a restart. After a few requests in a row that need a
            # quarter of it or less, rebuild it to fit them.
            if gd.max_len > _GRAPH_MIN_LEN and start * _GRAPH_SHRINK_RATIO <= gd.max_len:
                self._graph_small_streak = getattr(self, "_graph_small_streak", 0) + 1
            else:
                self._graph_small_streak = 0
            if self._graph_small_streak < _GRAPH_SHRINK_AFTER:
                gd.limit = max(gd.max_len, _pow2_at_least(needed_len))
                return gd
            self._graph_small_streak = 0
            logger.info("CUDA-graph decoder: shrinking static KV from %d tokens (recent requests need <= %d)",
                        gd.max_len, start)
            length = _GRAPH_MIN_LEN
        else:
            self._graph_small_streak = 0
            length = max(_GRAPH_MIN_LEN, gd.max_len if gd is not None else 0)
        limit = max(length, _pow2_at_least(needed_len))
        while length < start:
            length *= 2
        self._drop_graph_decoder()
        try:
            per_token = _static_kv_bytes_per_token(self.model.config.get_text_config()) / 2 ** 20
            torch.cuda.empty_cache()  # our own cached blocks read as used below
            free_mb = torch.cuda.mem_get_info()[0] / 2 ** 20
            # Growing to the limit holds the last buffer and the next at once.
            if length < limit and free_mb < per_token * (limit + limit // 2) + _GRAPH_VRAM_MARGIN_MB:
                length = limit
            need_mb = per_token * length
            if free_mb < need_mb + _GRAPH_VRAM_MARGIN_MB:
                logger.info("CUDA-graph decode skipped: static KV for %d tokens needs %.0fMB, %.0fMB free",
                            length, need_mb, free_mb)
                return None
            self._graph_decoder = _GraphDecoder(self.model, length, self.model.device, limit=limit)
            logger.info("CUDA-graph decoder: static KV %d tokens (~%.0fMB), may grow to %d", length, need_mb, limit)
            return self._graph_decoder
        except Exception as e:
            self._graph_disabled = True
            logger.warning("CUDA-graph decode disabled for this process: %s", e)
            return None

    def _drop_graph_decoder(self):
        """Release the decoder and its graphs (model swapped, reloaded or resized)."""
        if getattr(self, "_graph_decoder", None) is not None:
            self._graph_decoder = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _drop_decode_graphs(self):
        """The model's modules or weights changed: recorded graphs are stale."""
        gd = getattr(self, "_graph_decoder", None)
        if gd is not None:
            gd.drop_graphs()

    def set_active_adapter(self, name: Optional[str]) -> Dict:
        """Switch to a specific adapter or back to base model.

        Args:
            name: Adapter name, or None for base model.
        """
        if name is not None and name not in self._adapters:
            return {"ok": False, "error": f"adapter '{name}' not loaded"}

        with self._lock:
            try:
                if name is None:
                    # Switch to base model
                    if self._peft_model is not None:
                        self._peft_model.disable_adapter_layers()
                    self._active_adapter = None
                    logger.info("Active adapter: base model")
                else:
                    if self._peft_model is not None:
                        self._peft_model.enable_adapter_layers()
                        self._peft_model.set_adapter(name)
                    self._active_adapter = name
                    logger.info("Active adapter: %s", name)

                return {"ok": True, "active": self._active_adapter,
                        "loaded": list(self._adapters.keys())}
            except Exception as e:
                logger.exception("Failed to set adapter '%s'", name)
                return {"ok": False, "error": str(e)}

    def adapter_status(self) -> Dict:
        """Return current adapter state."""
        return {
            "active": self._active_adapter,
            "loaded": list(self._adapters.keys()),
            "base_model": self.model_path,
        }

    def load_sae_atlas(self, path: str, layers=None) -> dict:
        """Load an atlas's SAE encoders and concept names for the activation stream.

        `path` holds layer_N.pt from sae_trainer and analysis.json. Only `layers` go
        on the device (each encoder is ~70 MB), and they join the sampled layers. A
        concept names a feature only where the atlas's analysis found it, on the
        analysis layer. An atlas for other weights would mean nothing: the caller
        chooses the one recorded on this model.
        """
        atlas_path = Path(path)
        wanted = set(layers or [])
        atlas, labels = {}, {}
        try:
            for layer_idx in sorted(wanted):
                file = atlas_path / f"layer_{layer_idx}.pt"
                if not file.exists():
                    logger.warning("SAE atlas %s has no layer %d", path, layer_idx)
                    continue
                d = torch.load(file, map_location="cpu", weights_only=True)
                dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
                atlas[layer_idx] = {k: d[k].to(self.device, dtype=dtype)
                                    for k in ("encoder_weight", "encoder_bias", "norm_mean", "norm_std")}
            analysis_file = atlas_path / "analysis.json"
            if analysis_file.exists():
                analysis = json.loads(analysis_file.read_text())
                names = labels.setdefault(int(analysis.get("analysis_layer", -1)), {})
                for concept, found in (analysis.get("domain_features") or {}).items():
                    for item in found:
                        names.setdefault(int(item["index"]), concept)
            self._sae_atlas = atlas or None
            self._sae_labels = labels
            self._sae_target_layers |= set(atlas)
            logger.info("SAE atlas loaded from %s: layers %s, %d named features",
                        path, sorted(atlas), sum(len(v) for v in labels.values()))
            return {"ok": bool(atlas), "layers": sorted(atlas), "named": sum(len(v) for v in labels.values())}
        except Exception as e:
            logger.warning("Failed to load SAE atlas from %s: %s", path, e)
            return {"ok": False, "error": str(e)}

    def _extract_target_hidden_states(self, hidden_states) -> Optional[dict]:
        """Extract only the SAE target layers from hidden_states tuple, freeing the rest.

        Returns a dict {layer_idx: tensor} containing only the layers we need
        for SAE monitoring, or None if hidden_states is empty/None.
        This avoids keeping all 32+ layers in memory during generation.
        """
        if hidden_states is None:
            return None
        num_layers = len(hidden_states)
        if num_layers == 0:
            return None
        result = {}
        for idx in self._sae_target_layers:
            if idx < num_layers:
                # Detach and clone the single tensor we need (last token only)
                result[idx] = hidden_states[idx][:, -1:, :].detach()
        return result if result else None

    # ── Vision-aware input preparation ───────────────────────────────────

    def _has_vision_content(self, messages: list) -> bool:
        """Check if any message contains image content (OpenAI multimodal format)."""
        if not self.has_vision:
            return False
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("image", "image_url"):
                        return True
        return False

    def _has_audio_content(self, messages: list) -> bool:
        """Check if any message contains audio content (OpenAI multimodal format).

        Supports two content types: 'audio' with raw bytes/array (rare),
        and 'audio_url' with data URI (data:audio/wav;base64,...) or a
        file path (/shared/... or file:///...). Mirrors _has_vision_content.
        """
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("audio", "audio_url", "input_audio"):
                        return True
        return False

    def _with_bos(self, text: str) -> str:
        """The prompt text with <bos> in front when the processor won't add it.
        Gemma 4 E4B's processor adds it; the 12B unified one doesn't, and
        without it every image and audio answer came back garbled ("border
        spaner surfing on a blue water mountain") while the text path, which
        tokenizes with special tokens, was fine (2026-11-07)."""
        tok = getattr(self.processor, "tokenizer", None) or getattr(self, "tokenizer", None)
        bos = getattr(tok, "bos_token", None)
        if not bos or text.startswith(bos):
            return text
        try:
            ids = self.processor(text=["x"], return_tensors="pt")["input_ids"][0].tolist()
            if ids and ids[0] == tok.bos_token_id:
                return text
        except Exception:
            pass
        return bos + text

    def _prepare_audio_inputs(self, messages: list, enable_thinking: bool = True) -> dict:
        """Process multimodal messages with audio through the Gemma 4 audio
        processor. Returns dict with input_ids, attention_mask, plus the
        audio-specific tensors (input_features, input_features_mask) ready
        for model.generate().

        Two content forms supported, mirroring _prepare_vision_inputs:
          - {"type": "audio", "audio": <np.ndarray>} — raw float32 16kHz mono
          - {"type": "audio_url", "audio_url": {"url": "data:audio/...;base64,..." | "/path"}}
        """
        import io as _io
        import wave as _wave
        import base64 as _b64
        import numpy as _np

        audio_tok = getattr(self.processor, "audio_token", None) or "<|audio|>"

        audios: list = []
        text_parts: list[str] = []

        def _decode_b64_or_path(url: str) -> _np.ndarray:
            if url.startswith("data:"):
                # data:audio/wav;base64,...
                _, b64 = url.split(",", 1)
                raw = _b64.b64decode(b64)
                # Try wave first (PCM WAV); fallback to scipy if available.
                try:
                    with _wave.open(_io.BytesIO(raw), "rb") as w:
                        n_ch = w.getnchannels()
                        sw = w.getsampwidth()
                        fr = w.getframerate()
                        nf = w.getnframes()
                        b = w.readframes(nf)
                except _wave.Error:
                    raise ValueError("audio_url base64 not a PCM WAV (other codecs need ffmpeg)")
            elif url.startswith("/") or url.startswith("file://"):
                path = url.replace("file://", "")
                with _wave.open(path, "rb") as w:
                    n_ch = w.getnchannels()
                    sw = w.getsampwidth()
                    fr = w.getframerate()
                    nf = w.getnframes()
                    b = w.readframes(nf)
            else:
                raise ValueError(f"Unsupported audio_url scheme: {url[:50]}")

            if sw == 2:
                data = _np.frombuffer(b, dtype="<i2").astype(_np.float32) / 32768.0
            elif sw == 4:
                data = _np.frombuffer(b, dtype="<i4").astype(_np.float32) / 2147483648.0
            else:
                data = (_np.frombuffer(b, dtype="u1").astype(_np.float32) - 128.0) / 128.0
            if n_ch > 1:
                data = data.reshape(-1, n_ch).mean(axis=1)
            if fr != 16000:
                # Linear resample (synthetic-grade; real audio should pre-resample)
                ratio = 16000 / fr
                new_len = int(round(len(data) * ratio))
                if new_len > 1:
                    xp = _np.linspace(0, 1, len(data), endpoint=False)
                    x_new = _np.linspace(0, 1, new_len, endpoint=False)
                    data = _np.interp(x_new, xp, data).astype(_np.float32)
            return data

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content")
            if isinstance(content, str):
                content_text = self.formatter.escape(content, role)
            elif isinstance(content, list):
                buf: list[str] = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type", "")
                    if ptype == "text":
                        buf.append(self.formatter.escape(part.get("text", ""), role))
                    elif ptype == "audio_url":
                        url = part.get("audio_url", {})
                        if isinstance(url, dict):
                            url = url.get("url", "")
                        try:
                            wav = _decode_b64_or_path(url)
                            audios.append(wav)
                            buf.append(audio_tok)
                        except Exception as e:
                            logger.warning("audio_url decode failed: %s", e)
                            buf.append(f"[audio decode failed: {e}]")
                    elif ptype == "audio" and "audio" in part:
                        a = part["audio"]
                        if isinstance(a, _np.ndarray):
                            audios.append(a.astype(_np.float32))
                            buf.append(audio_tok)
                        else:
                            logger.warning("Unsupported 'audio' payload type: %s", type(a).__name__)
                content_text = "".join(buf).strip()
            else:
                content_text = self.formatter.escape(content, role)

            text_parts.append(self.formatter.format_message(role, content_text, raw=True))

        if not audios:
            raise ValueError("_prepare_audio_inputs called but no audio found in messages")

        # The request's thinking setting, as on the text path (2026-11-07): always
        # True gave a stock Gemma 4 a thought channel, and a house-trained 12B an
        # opening it had only seen with thinking off.
        text_parts.append(self.formatter.assistant_prefix(enable_thinking=enable_thinking))
        text_input = "\n".join(text_parts)

        # Note: NO truncation — Gemma4Processor truncates input_features
        # incorrectly when truncation=True (clips to ~6 frames even when
        # input_ids is well below max_length). Audio prompts are short.
        text_input = self._with_bos(text_input)
        inputs = self.processor(
            text=[text_input],
            audio=audios,
            return_tensors="pt",
            padding=True,
            sampling_rate=16000,
        )

        device = self.model.device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        return inputs

    def _prepare_vision_inputs(self, messages: list, enable_thinking: bool = True) -> dict:
        """Process multimodal messages through the VL processor.

        Handles OpenAI-format vision messages where content is a list:
            [{"type": "text", "text": "..."}, {"type": "image", "image": <PIL>}]
        Also handles image_url with base64 data URIs or file paths.

        Uses the engine's ChatFormatter (not processor.apply_chat_template)
        because Gemma 4's tokenizer/processor ship without a chat template
        for multimodal content. We build the prompt text manually with role
        turn tags plus <|image>…<|image|>…<image|> placeholder blocks, then
        pass text + images to the processor which expands the placeholder
        token into N image soft tokens and emits pixel_values.

        Returns a dict of tensors ready for model.generate() or model().
        """
        import base64 as _b64
        import io as _io
        from PIL import Image

        # Inline image placeholder. Gemma 4's processor expands a bare
        # "<|image|>" token (id 258880) into num_image_soft_tokens (256 on
        # E4B) AND auto-wraps it with boi/eoi at call time. Writing our own
        # "<|image>…<|image|>…<image|>" wrappers produces DOUBLE boi/eoi,
        # which neither the trained LM nor the base model has ever seen —
        # makes vision output garbage. Keep this bare.
        img_tok = getattr(self.processor, "image_token", None) or "<|image|>"
        image_block = img_tok

        # Walk every message, extract images in order, and build the flat
        # text version of that message's content. Images are kept in a
        # parallel list for the processor; in the text we emit an image
        # block at each image's position so spatial alignment is preserved
        # when two or more images are interleaved with text.
        images: list = []
        text_parts: list[str] = []

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content")

            if isinstance(content, str):
                content_text = self.formatter.escape(content, role)
            elif isinstance(content, list):
                buf: list[str] = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type", "")
                    if ptype == "text":
                        buf.append(self.formatter.escape(part.get("text", ""), role))
                    elif ptype == "image" and "image" in part:
                        img = part["image"]
                        if not isinstance(img, Image.Image):
                            img = Image.open(img).convert("RGB")
                        else:
                            img = img.convert("RGB") if img.mode != "RGB" else img
                        images.append(img)
                        buf.append(image_block)
                    elif ptype == "image_url":
                        url = part.get("image_url", {})
                        if isinstance(url, dict):
                            url = url.get("url", "")
                        img = None
                        if url.startswith("data:image"):
                            _, b64data = url.split(",", 1)
                            img = Image.open(_io.BytesIO(_b64.b64decode(b64data))).convert("RGB")
                        elif url.startswith("/") or url.startswith("file://"):
                            path = url.replace("file://", "")
                            img = Image.open(path).convert("RGB")
                        else:
                            logger.warning("Unsupported image_url scheme: %s", url[:50])
                            continue
                        images.append(img)
                        buf.append(image_block)
                content_text = "".join(buf).strip()
            else:
                content_text = self.formatter.escape(content, role)

            text_parts.append(self.formatter.format_message(role, content_text, raw=True))

        if not images:
            raise ValueError("_prepare_vision_inputs called but no images found in messages")

        # Append the assistant generation prompt so the model knows where to
        # start emitting its reply.
        # The request's thinking setting, as on the text path (2026-11-07): always
        # True gave a stock Gemma 4 a thought channel, and a house-trained 12B an
        # opening it had only seen with thinking off.
        text_parts.append(self.formatter.assistant_prefix(enable_thinking=enable_thinking))
        text_input = "\n".join(text_parts)

        text_input = self._with_bos(text_input)
        inputs = self.processor(
            text=[text_input],
            images=images,
            return_tensors="pt",
            padding=True,
        )

        device = self.model.device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        return inputs

    def read_hidden(self, messages: list, layers=None, enable_thinking: bool = False) -> dict:
        """The last prompt token's hidden state for chosen layers, read-only
        (d3px): {"layers": {layer: [float, ...]}, "prompt_tokens", "n_embd"}.
        Same shape as gaia_cpp's /hidden/read, so the reading organ's probes
        work on this engine too: in gear 2 Prime runs here on the GPU and
        couldn't read at all (2026-12-06). Layer i is the output of block i;
        default every fourth and the last, as gaia_cpp."""
        import torch
        if any(not isinstance(m.get("content"), str) for m in messages or []):
            raise ValueError("hidden/read takes text messages only")
        with self._lock:
            _require_cuda_healthy(self.device)
            prompt = self.formatter.format_conversation(messages, enable_thinking=enable_thinking)
            ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                out = self.model(ids, use_cache=False, output_hidden_states=True)
            hs = out.hidden_states
            n_layers = len(hs) - 1
            want = [int(x) for x in layers] if layers else sorted(set(range(0, n_layers, 4)) | {n_layers - 1})
            bad = [x for x in want if not 0 <= x < n_layers]
            if bad:
                raise ValueError(f"layers out of range 0..{n_layers - 1}: {bad}")
            got = {x: hs[x + 1][0, -1].float().cpu().tolist() for x in want}
            n_embd = int(hs[0].shape[-1])
            del out, hs
        return {"layers": got, "prompt_tokens": int(ids.shape[1]), "n_embd": n_embd}

    def generate(self, messages: list, max_tokens: int = 512,
                 temperature: float = 0.7, top_p: float = 0.9,
                 skip_prefix: bool = False,
                 enable_thinking: bool = True,
                 repetition_penalty: float = 1.1,
                 stop=None, include_stop_str_in_output: bool = False,
                 native_thinking: bool = False,
                 session_id: str = "", turn_id: str = "",
                 thinking_budget: int = 0, thinking_close_text: str = "") -> dict:
        """Generate a chat completion with full introspection.

        Args:
            skip_prefix: If True, use slim mode — cache the few-shot
                structure as KV prefix, inject only clock + user query
                as dynamic tokens. ~20 tokens/request instead of ~240.
            enable_thinking: If False, inject empty <think> block to
                suppress Qwen3 chain-of-thought mode.
            repetition_penalty: Divides logits of previously-generated
                tokens by this factor before softmax (>1.0 discourages
                repetition). Default 1.1 — mild penalty that breaks
                degenerate "I'm not sure what to do" × N loops observed
                with V11 adapter (GAIA_Project-0xw) without distorting
                the natural-language distribution. Set to 1.0 to
                disable.
            stop: string or list of strings; generation ends at the first
                one (OpenAI/vLLM semantics: excluded from the text unless
                include_stop_str_in_output). gaia-core stops Core at
                "</tool_call>" — everything after is waste, often a made-up
                <tool_result> (ecnc).
        """
        _stops = _normalize_stop(stop)
        with self._lock:
            # Fail fast on a dead CUDA context (GAIA_Project-448j/t0f2) instead
            # of crashing many frames deep inside audio/vision/text generation —
            # every branch below eventually touches the GPU if self.device=='cuda'.
            _require_cuda_healthy(self.device)

            import time as _time
            from datetime import datetime, timezone, timedelta

            # Compute current time (used by both modes)
            try:
                from gaia_engine.config import local_now
                now_local, _tz_label = local_now()
                now_utc = now_local.astimezone(timezone.utc)
                utc_str = now_utc.strftime('%H:%M UTC')
                local_str = now_local.strftime('%I:%M %p') + f" {_tz_label} (Local)"
                local_simple = now_local.strftime('%-I:%M %p') + f" {_tz_label}, " + now_local.strftime('%A, %B %d, %Y')
                date_str = now_local.strftime('%A, %B %d, %Y')
            except Exception:
                utc_str = _time.strftime('%H:%M UTC', _time.gmtime())
                local_str = ""
                local_simple = utc_str
                date_str = ""

            # ── AUDIO MODE: audio input via processor ──────────────────
            # (Checked before vision because a turn could carry both;
            # audio path also handles the text-only fields the same way.)
            if self._has_audio_content(messages):
                logger.info("Audio content detected — using multimodal processor path")
                audio_inputs = self._prepare_audio_inputs(messages, enable_thinking=enable_thinking)
                input_ids = audio_inputs.pop("input_ids")
                total_input = input_ids.shape[1]
                past_kv = None
                prefix_len = 0

                with torch.no_grad():
                    output_ids = self.model.generate(
                        input_ids=input_ids,
                        **{k: v for k, v in audio_inputs.items()},
                        max_new_tokens=max_tokens,
                        temperature=temperature if temperature > 0 else None,
                        do_sample=temperature > 0,
                        top_p=top_p if temperature > 0 else None,
                    )

                generated_ids = output_ids[0][input_ids.shape[1]:]
                text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                if _stops:  # model.generate() can't stop on strings; cut after
                    text, _ = _cut_at_stop(text, _stops, include_stop_str_in_output)
                if self._active_adapter is None:
                    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

                self._request_count += 1
                self._total_tokens += len(generated_ids)

                return {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": self.model_path,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": _clean_response_text(text)},
                                 "finish_reason": "stop" if len(generated_ids) < max_tokens else "length"}],
                    "usage": {
                        "prompt_tokens": total_input,
                        "completion_tokens": len(generated_ids),
                        "total_tokens": total_input + len(generated_ids),
                        "cached_prefix_tokens": 0,
                        "mean_entropy": 0.0,
                        "audio": True,
                    },
                }

            # ── VISION MODE: multimodal input via processor ────────────
            if self._has_vision_content(messages):
                logger.info("Vision content detected — using multimodal processor path")
                vision_inputs = self._prepare_vision_inputs(messages, enable_thinking=enable_thinking)
                input_ids = vision_inputs.pop("input_ids")
                total_input = input_ids.shape[1]
                past_kv = None
                prefix_len = 0

                # First forward — vision uses model.generate() for the prefill
                # since it needs pixel_values/image_grid_thw handled by the model
                capture = self.monitor.enabled
                with torch.no_grad():
                    output_ids = self.model.generate(
                        input_ids=input_ids,
                        **{k: v for k, v in vision_inputs.items()},
                        max_new_tokens=max_tokens,
                        temperature=temperature if temperature > 0 else None,
                        do_sample=temperature > 0,
                        top_p=top_p if temperature > 0 else None,
                    )

                # Decode only generated tokens
                generated_ids = output_ids[0][input_ids.shape[1]:]
                text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                if _stops:  # model.generate() can't stop on strings; cut after
                    text, _ = _cut_at_stop(text, _stops, include_stop_str_in_output)
                # Preserve <think>...</think> when an adapter is active —
                # adapter-driven deliberation depends on the thinking trace
                # being visible to downstream parsers. For base-model
                # inference, strip as before to keep responses tidy.
                if "<think>" in text and self._active_adapter is None:
                    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)

                self._request_count += 1
                self._total_tokens += len(generated_ids)

                return {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": self.model_path,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": _clean_response_text(text)},
                                 "finish_reason": "stop" if len(generated_ids) < max_tokens else "length"}],
                    "usage": {
                        "prompt_tokens": total_input,
                        "completion_tokens": len(generated_ids),
                        "total_tokens": total_input + len(generated_ids),
                        "cached_prefix_tokens": 0,
                        "mean_entropy": 0.0,
                        "vision": True,
                    },
                }

            if skip_prefix:
                # ── SLIM MODE: full few-shot prompt with live clock ──
                # The entire slim prompt (system + few-shot examples) is sent
                # as-is with the current time injected. The prefix cache handles
                # caching — the prompt changes only when the minute changes
                # (clock hash invalidation), so most requests hit the cache.
                system = ""
                conversation = []
                for msg in messages:
                    if msg.get("role") == "system":
                        system = msg.get("content", "")
                    else:
                        conversation.append(msg)

                # Replace any time placeholder in system with live time
                import re as _re
                system = _re.sub(r'The current time is EXACTLY [^.]+\.', f'The current time is EXACTLY {local_simple}.', system)
                # Legacy fallback for old format
                system = _re.sub(r'The time is [^.]+\.', f'The time is {local_simple}.', system)

                # Cache the full system+fewshot as a single prefix
                # Build all few-shot messages EXCEPT the last user message (actual query)
                fewshot_parts = []
                for msg in conversation[:-1]:  # all but last
                    content = msg.get("content", "")
                    # Replace time in few-shot assistant answers with live time
                    if msg.get("role") == "assistant" and ("AM" in content or "PM" in content):
                        content = _re.sub(r"It's [^.]+\.", f"It's {local_simple}.", content)
                        content = _re.sub(r"it's [^.]+\.", f"it's {local_simple}.", content)
                    fewshot_parts.append(self.formatter.format_message(msg['role'], content))
                fewshot_text = "\n".join(fewshot_parts)

                # Cache as segments — invalidated when clock minute changes
                self.prefix_cache.update_segment("identity", system)
                self.prefix_cache.update_segment("tools", fewshot_text)
                self.prefix_cache.update_segment("world_state", "")

                past_kv, prefix_len = self.prefix_cache.get_kv()

                # Dynamic part: only the user's actual question (~10 tokens)
                actual_question = conversation[-1].get("content", "") if conversation else ""
                conv_text = (self.formatter.format_message("user", actual_question)
                             + "\n" + self.formatter.assistant_prefix(enable_thinking, native_thinking))

                if past_kv is not None:
                    input_ids = self.tokenizer.encode(conv_text, return_tensors="pt",
                                                       add_special_tokens=False).to(self.model.device)
                    total_input = prefix_len + input_ids.shape[1]
                else:
                    full = self.formatter.format_system(system) + "\n" + fewshot_text + "\n" + conv_text
                    input_ids = self.tokenizer.encode(full, return_tensors="pt").to(self.model.device)
                    total_input = input_ids.shape[1]

            else:
                # ── FULL MODE: identity + awareness + clock prefix ──
                system = ""
                conversation = []
                for msg in messages:
                    if msg.get("role") == "system":
                        system = msg.get("content", "")
                    else:
                        conversation.append(msg)

                # CogPacket compression — skip sections already in KV cache or weights
                from gaia_engine.config import COGPACKET_COMPRESS_ENABLED
                if system and len(system) > 500 and COGPACKET_COMPRESS_ENABLED:
                    try:
                        from gaia_engine.cogpacket_compressor import compress_system_prompt
                        system = compress_system_prompt(
                            system,
                            kv_cache=self.prefix_cache,
                            awareness=self.awareness,
                            sae_confident_topics=["identity"],
                        )
                    except Exception as e:
                        logger.debug("CogPacket compression failed (using full prompt): %s", e)

                # KV prefix cache — identity + situational awareness
                past_kv = None
                prefix_len = 0
                if system:
                    self.prefix_cache.update_segment("identity", system)
                    # Slim mode's few-shot turns are its own; a full-mode caller
                    # sends its whole prompt (8xr4.24).
                    self.prefix_cache.update_segment("tools", "")

                    if self.awareness:
                        user_text = " ".join(m.get("content", "") for m in conversation)
                        boosts = {}
                        operational_signals = ['port', 'service', 'gaia-', 'tier', 'gpu', 'model', 'architecture']
                        if any(sig in user_text.lower() for sig in operational_signals):
                            boosts = {"operational": 0.5}
                        awareness_text = self.awareness.compose_awareness_text(
                            context=user_text, boost_categories=boosts,
                        )
                        if awareness_text:
                            self.prefix_cache.update_segment("world_state", awareness_text)

                    past_kv, prefix_len = self.prefix_cache.get_kv()

                # Clock injection (Core/Prime get dual format)
                parts = []
                if local_str and date_str:
                    parts.append(self.formatter.format_system(f"[Clock: {local_str}, {date_str} | {utc_str}]"))
                elif local_str:
                    parts.append(self.formatter.format_system(f"[Clock: {local_str} | {utc_str}]"))
                else:
                    parts.append(self.formatter.format_system(f"[Clock: {utc_str}]"))
                for msg in conversation:
                    parts.append(self.formatter.format_message(msg['role'], msg['content']))
                parts.append(self.formatter.assistant_prefix(enable_thinking, native_thinking))
                conv_text = "\n".join(parts)

                if past_kv is not None:
                    input_ids = self.tokenizer.encode(conv_text, return_tensors="pt",
                                                       add_special_tokens=False).to(self.model.device)
                    total_input = prefix_len + input_ids.shape[1]
                else:
                    full = self.formatter.format_system(system) + "\n" + conv_text if system else conv_text
                    input_ids = self.tokenizer.encode(full, return_tensors="pt").to(self.model.device)
                    total_input = input_ids.shape[1]

            # ── Fused generation loop ────────────────────────────────────
            generated = []
            current_kv = past_kv

            # First forward — process input (skip hidden states capture on prompt
            # forward — storing all-layer activations for 300+ tokens at once
            # requires ~1.7GB extra VRAM which OOMs on 16GB GPU)
            capture = self.monitor.enabled
            if capture:
                from gaia_engine.config import ENGINE_TIER
            # logits_to_keep=1: only the last position's logits are needed for
            # next-token generation. Computing them for the whole prompt
            # (seq_len × 262k vocab → ~1-1.4GB) OOMs the prefill on a 16GB GPU.
            # uapv: text requests decode through the static-KV CUDA-graph
            # decoder when it fits; otherwise the dynamic-cache loop below.
            _gd = self._graph_decoder_for(total_input + max_tokens + 1, (getattr(self, "_active_adapter", None), capture),
                                          start_len=total_input + _GRAPH_START_AHEAD)
            out = None
            if _gd is not None:
                try:
                    logits = _gd.prefill(input_ids, past_kv, prefix_len if past_kv is not None else 0)
                except Exception as e:
                    logger.warning("CUDA-graph prefill failed; using the dynamic cache: %s", e)
                    self._drop_graph_decoder()
                    _gd = None
            if _gd is None:
                out = self.model(input_ids, past_key_values=current_kv,
                                  use_cache=True, output_hidden_states=False,
                                  logits_to_keep=1)
                current_kv = out.past_key_values
                logits = out.logits[:, -1, :]

            if capture and hasattr(out, "hidden_states") and out.hidden_states:
                filtered = self._extract_target_hidden_states(out.hidden_states)
                snapshot = self.monitor.capture(filtered, atlas=self._sae_atlas)
                if snapshot:
                    _write_activation(ENGINE_TIER, "<prompt>", 0, session_id,
                                      snapshot, self._sae_labels, turn_id, self.model_path)
            del out  # Free full output immediately

            # Autoregressive loop — minimal overhead, with entropy tracking
            _stop_ids = self.formatter.stop_token_ids
            # Suppress think token — model defaults to thinking mode.
            # We mask it in logits so the model generates the answer directly.
            # Token ID varies by model family — resolve dynamically via formatter
            _think_token_id = self.tokenizer.convert_tokens_to_ids(self.formatter.think_token)
            if _think_token_id is None or _think_token_id == self.tokenizer.unk_token_id:
                _think_token_id = -1  # Not in vocab — skip suppression
            # Native thinking gets one thought: once </think> is out, <think>
            # is masked again. Prime's adapter otherwise re-opened the thought
            # on long prompts, looping think → </think> → <think> until
            # max_tokens without answering, and the last loop was voiced.
            _think_close_id = _think_close_token_id(self.tokenizer)
            _budget_ids = _budget_close_ids(self.tokenizer, _think_close_id, thinking_close_text)
            _budget_state: dict = {}
            _thought_closed = False
            _eos_only = {self.formatter.eos_token_id}  # always stop immediately
            _soft_stop = _stop_ids - _eos_only  # stop after min tokens (e.g. <turn|>)
            _MIN_TOKENS_BEFORE_SOFT_STOP = 3
            _stopped = False  # ended on a `stop` string
            _entropy_sum = 0.0
            _entropy_count = 0
            # Apply repetition penalty over a sliding window of recent
            # tokens. 256 is large enough to span an entire "I'm not sure
            # what to do." loop body (~7 tokens × 30+ repetitions) while
            # keeping the cost negligible. We use a set for O(1) lookup
            # and update incrementally as we append.
            _rep_window_set: set[int] = set()
            _decode_t0 = time.time()
            for step in range(max_tokens):
                # Suppress <think> if the token exists in this model's vocab —
                # unless the caller asked for the model's native thinking
                # (isep: Prime's thinking adapter opens a <think> block, and
                # with it masked wrote an empty one and answered unthought).
                if (not native_thinking or _thought_closed) and 0 <= _think_token_id < logits.shape[-1]:
                    logits[0, _think_token_id] = float("-inf")

                # Repetition penalty — HF-style two-sided rescaling so it
                # works for both positive and negative logits. Applied
                # before temperature/top_p so the penalty interacts with
                # the actual sampling distribution.
                logits = _apply_repetition_penalty(logits, _rep_window_set, repetition_penalty)

                # Sample with single-pass softmax (avoid redundant computation)
                if temperature > 0:
                    scaled = logits / temperature
                    if top_p < 1.0:
                        probs = F.softmax(scaled, dim=-1)
                        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                        cumprobs = torch.cumsum(sorted_probs, dim=-1)
                        mask = (cumprobs - sorted_probs) >= top_p
                        sorted_probs[mask] = 0.0
                        sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)  # renormalize
                        # Track entropy from the pre-nucleus probs
                        _entropy_sum += -(probs * torch.log(probs + 1e-10)).sum().item()
                        _entropy_count += 1
                        sample_idx = torch.multinomial(sorted_probs, 1)
                        next_id = sorted_idx.gather(1, sample_idx)
                    else:
                        probs = F.softmax(scaled, dim=-1)
                        _entropy_sum += -(probs * torch.log(probs + 1e-10)).sum().item()
                        _entropy_count += 1
                        next_id = torch.multinomial(probs, 1)
                else:
                    # Greedy — entropy from raw logits
                    probs = F.softmax(logits, dim=-1)
                    _entropy_sum += -(probs * torch.log(probs + 1e-10)).sum().item()
                    _entropy_count += 1
                    next_id = logits.argmax(dim=-1, keepdim=True)
                next_id = _close_thought_at_budget(next_id, generated, thinking_budget,
                                                   native_thinking and not _thought_closed,
                                                   _budget_ids, _budget_state)

                token = next_id.item()
                if token in _eos_only:
                    break
                if token in _soft_stop and step >= _MIN_TOKENS_BEFORE_SOFT_STOP:
                    break
                generated.append(token)
                if token == _think_close_id:
                    _thought_closed = True
                if _stops and any(s_ in self.tokenizer.decode(
                        generated[-_STOP_TAIL_TOKENS:], skip_special_tokens=True) for s_ in _stops):
                    _stopped = True
                    break
                # Slide the repetition-penalty window forward
                _slide_repetition_window(_rep_window_set, generated, token)

                # Forward single token — capture hidden states every Nth token
                _need_hidden = capture and (step % _SAE_STREAM_EVERY_N == 0)
                if _gd is not None:
                    logits, _hidden = _gd.step(next_id, (getattr(self, "_active_adapter", None), capture))
                    out = _DecodeOut(_hidden if _need_hidden else None)
                else:
                    out = self.model(next_id, past_key_values=current_kv,
                                     use_cache=True, output_hidden_states=_need_hidden)
                    current_kv = out.past_key_values
                    logits = out.logits[:, -1, :]

                if _need_hidden and hasattr(out, "hidden_states") and out.hidden_states:
                    filtered = self._extract_target_hidden_states(out.hidden_states)
                    snapshot = self.monitor.capture(filtered, atlas=self._sae_atlas)
                    if snapshot:
                        _write_activation(
                            ENGINE_TIER,
                            self.tokenizer.decode([token]),
                            step + 1, session_id,
                            snapshot, self._sae_labels, turn_id, self.model_path)
                del out

            # Decode (the native thought channel, if any, travels separately
            # as reasoning_content — h1ok)
            _thought, _answer_ids = _split_thought_tokens(self.tokenizer, generated)
            text = self.tokenizer.decode(_answer_ids, skip_special_tokens=True)
            if _stops:
                text, _ = _cut_at_stop(text, _stops, include_stop_str_in_output)
            # Qwen3's <think>...</think> survives decoding as text: it travels
            # as reasoning_content too (isep), with or without an adapter, so
            # the answer is never the thought and the thought is never lost.
            if _thought is None:
                from gaia_engine.thoughts import split_think_text
                if native_thinking and self.formatter.family != "gemma4":
                    # The prompt opened the thought (assistant_prefix), so the
                    # text starts inside it: one never closed is all thought.
                    text = "<think>\n" + text
                _thought, text = split_think_text(text)

            # Tool-call passthrough (2026-05-15, GAIA_Project-8x1):
            # Previously this block stripped ALL <tool_call>...</tool_call>
            # output as "hallucinated." That was the right call before
            # tool-routing training was reliable, but the engine is the
            # wrong layer to decide what's a hallucination — it lacks the
            # agent's context about whether tools are available, what the
            # user asked for, and whether the JSON parses. Stripping here
            # meant V8-V11 tool-call training appeared to fail end-to-end
            # even though the model was correctly emitting the JSON envelope
            # — the engine deleted it before the user saw it.
            #
            # Tool-call blocks now pass through unchanged. The agent layer
            # (gaia-core's output_router + agent_core tool parsing) is the
            # right place to validate, parse, and execute — or treat as
            # natural text if parsing fails.
            #
            # Only the <blockquote> stripper remains because that's a
            # genuine chat-template artifact, not structured agent output.
            if text.startswith("<blockquote>"):
                text = re.sub(r'<blockquote>.*?</blockquote>\s*', '', text, flags=re.DOTALL).strip()
                if not text:
                    # blockquote contained the question echo — extract after it
                    text = re.sub(r'^<blockquote>[^<]*', '', text).strip()

            # Strip hallucinated multi-turn continuations.
            # The model sometimes generates "user\n..." after its response.
            if text:
                _turn_markers = re.search(
                    r'\n(?:user(?:_\w+)?|assistant|system)(?:\s*[:|\n])',
                    text, re.IGNORECASE,
                )
                if _turn_markers:
                    text = text[:_turn_markers.start()].rstrip()

            self._request_count += 1
            self._total_tokens += len(generated)
            self._note_speed(len(generated), time.time() - _decode_t0, total_input, _gd, "generate")

            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.model_path,
                "choices": [{"index": 0, "message": {
                                 "role": "assistant", "content": _clean_response_text(text),
                                 **({"reasoning_content": _thought} if _thought is not None else {})},
                             "finish_reason": "stop" if _stopped or len(generated) < max_tokens else "length"}],
                "usage": {
                    "prompt_tokens": total_input,
                    "completion_tokens": len(generated),
                    "total_tokens": total_input + len(generated),
                    "cached_prefix_tokens": prefix_len if past_kv is not None else 0,
                    "mean_entropy": round(_entropy_sum / max(_entropy_count, 1), 4),
                },
            }

    def generate_stream(self, messages: list, max_tokens: int = 512,
                         temperature: float = 0.7, top_p: float = 0.9,
                         session_id: str = "", stop=None,
                         include_stop_str_in_output: bool = False,
                         native_thinking: bool = False, turn_id: str = "",
                         thinking_budget: int = 0, thinking_close_text: str = "",
                         repetition_penalty: float = 1.1):
        """Generate a chat completion with per-token streaming.

        Yields dicts with delta content for each token, compatible with
        the OpenAI SSE streaming format. Final yield has finish_reason.

        When the activation monitor is enabled, also writes per-token
        activation snapshots to ``/logs/activation_stream.jsonl`` for
        the Neural Mind Map visualization.

        `stop` / `include_stop_str_in_output`: as in generate(). Text that
        could be the start of a stop string is held back until it can't
        be, so an excluded stop string never reaches the client.
        """
        _stops = _normalize_stop(stop)
        _holdback = max((len(s_) for s_ in _stops), default=1) - 1
        # Reuse the same setup as generate() — build input_ids and KV cache
        # This is a simplified version that skips prefix cache for streaming
        with self._lock:
            # See generate()'s matching check — GAIA_Project-448j/t0f2.
            _require_cuda_healthy(self.device)

            # ── VISION MODE: non-streaming fallback for multimodal ────
            # Vision uses model.generate() which doesn't support our custom
            # token-by-token loop (needs pixel_values in the initial forward).
            # We generate the full response then yield it in chunks.
            if self._has_vision_content(messages):
                logger.info("Vision content in stream — using generate() fallback")
                result = None
                # Temporarily release lock to call generate()
                # (generate() acquires its own lock)
                self._lock.release()
                try:
                    result = self.generate(messages, max_tokens=max_tokens,
                                           temperature=temperature, top_p=top_p,
                                           stop=_stops,
                                           include_stop_str_in_output=include_stop_str_in_output)
                finally:
                    self._lock.acquire()

                if result:
                    text = result["choices"][0]["message"]["content"]
                    gen_id = result["id"]
                    # Yield in chunks to simulate streaming
                    chunk_size = 4  # ~4 chars at a time
                    for i in range(0, len(text), chunk_size):
                        yield {
                            "id": gen_id,
                            "choices": [{"delta": {"content": text[i:i+chunk_size]}, "finish_reason": None}],
                        }
                    yield {
                        "id": gen_id,
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": result.get("usage", {}),
                    }
                return

            system = ""
            conversation = []
            for msg in messages:
                if msg.get("role") == "system":
                    system = msg.get("content", "")
                else:
                    conversation.append(msg)

            # Build prompt
            all_msgs = []
            if system:
                all_msgs.append({"role": "system", "content": system})
            all_msgs.extend(conversation)
            # native_thinking opens the thought in the prompt, as generate()
            # does (without it Prime often skipped thinking on the stream).
            # The stream carries raw text and its consumer finds the thought
            # by its <think> marker, so the opener the prompt wrote is sent
            # as the first piece of text.
            prompt = self.formatter.format_conversation(all_msgs, enable_thinking=True,
                                                        native_thinking=native_thinking)
            _opener = ("<think>\n" if native_thinking
                       and getattr(self.formatter, "family", "") != "gemma4" else "")

            input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.model.device)
            _stop_ids = self.formatter.stop_token_ids
            _eos_only = {self.formatter.eos_token_id}
            _soft_stop = _stop_ids - _eos_only
            _MIN_TOKENS_BEFORE_SOFT_STOP = 3

            # Suppress think token (model-family-aware)
            _think_token_id = -1
            try:
                _ids = self.tokenizer.encode(self.formatter.think_token, add_special_tokens=False)
                if _ids:
                    _think_token_id = _ids[-1]
            except Exception:
                pass
            # One thought per turn in native mode (see generate)
            _think_close_id = _think_close_token_id(self.tokenizer)
            _budget_ids = _budget_close_ids(self.tokenizer, _think_close_id, thinking_close_text)
            _budget_state: dict = {}
            _thought_closed = False
            # The same repetition penalty generate() has had since 0xw: the
            # stream never had one, and a practice answer looped on one
            # regex fragment ~100 times until the patch was cut (2026-12-13).
            _rep_window_set: set[int] = set()

            # Activation streaming setup
            _capture = self.monitor.enabled
            from gaia_engine.config import ENGINE_TIER
            _tier = ENGINE_TIER

            # Skip hidden states on prompt forward — all-layer activations for
            # long prompts OOM on 16GB GPU. Capture during autoregressive loop only.
            # logits_to_keep=1: only the last position's logits are needed for
            # next-token generation. Computing them for the whole prompt
            # (seq_len × 262k vocab → ~1-1.4GB) OOMs the prefill on a 16GB GPU.
            _gd = self._graph_decoder_for(input_ids.shape[1] + max_tokens + 1, (getattr(self, "_active_adapter", None), _capture),
                                          start_len=input_ids.shape[1] + _GRAPH_START_AHEAD)
            out = None
            if _gd is not None:
                try:
                    logits = _gd.prefill(input_ids)
                except Exception as e:
                    logger.warning("CUDA-graph prefill failed; using the dynamic cache: %s", e)
                    self._drop_graph_decoder()
                    _gd = None
            if _gd is None:
                out = self.model(input_ids, use_cache=True,
                                 output_hidden_states=False, logits_to_keep=1)
                current_kv = out.past_key_values
                logits = out.logits[:, -1, :]

            # Capture initial hidden states if monitor enabled
            if _capture and hasattr(out, "hidden_states") and out.hidden_states:
                filtered = self._extract_target_hidden_states(out.hidden_states)
                snapshot = self.monitor.capture(filtered, atlas=self._sae_atlas)
                if snapshot:
                    _write_activation(_tier, "<prompt>", 0, session_id,
                                      snapshot, self._sae_labels, turn_id, self.model_path)
            del out  # Free full output immediately

            generated = []
            gen_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
            prev_text = ""
            if _opener:
                yield {"id": gen_id,
                       "choices": [{"delta": {"content": _opener}, "finish_reason": None}]}

            _decode_t0 = time.time()
            for step in range(max_tokens):
                if (not native_thinking or _thought_closed) and 0 <= _think_token_id < logits.shape[-1]:
                    logits[0, _think_token_id] = float("-inf")
                logits = _apply_repetition_penalty(logits, _rep_window_set, repetition_penalty)

                # Sample — single-pass softmax (no redundant computation)
                if temperature > 0:
                    scaled = logits / temperature
                    if top_p < 1.0:
                        probs = F.softmax(scaled, dim=-1)
                        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                        cumprobs = torch.cumsum(sorted_probs, dim=-1)
                        mask = (cumprobs - sorted_probs) >= top_p
                        sorted_probs[mask] = 0.0
                        sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
                        sample_idx = torch.multinomial(sorted_probs, 1)
                        next_id = sorted_idx.gather(1, sample_idx)
                    else:
                        next_id = torch.multinomial(F.softmax(scaled, dim=-1), 1)
                else:
                    next_id = logits.argmax(dim=-1, keepdim=True)
                next_id = _close_thought_at_budget(next_id, generated, thinking_budget,
                                                   native_thinking and not _thought_closed,
                                                   _budget_ids, _budget_state)

                token = next_id.item()
                if token in _eos_only:
                    break
                if token in _soft_stop and step >= _MIN_TOKENS_BEFORE_SOFT_STOP:
                    break
                generated.append(token)
                if token == _think_close_id:
                    _thought_closed = True
                _slide_repetition_window(_rep_window_set, generated, token)

                # Decode incrementally — get the new text added by this token
                full_text = self.tokenizer.decode(generated, skip_special_tokens=True)
                if _stops:
                    cut, _hit = _cut_at_stop(full_text, _stops, include_stop_str_in_output)
                    if _hit:
                        if cut[len(prev_text):]:
                            yield {"id": gen_id,
                                   "choices": [{"delta": {"content": cut[len(prev_text):]},
                                                "finish_reason": None}]}
                        prev_text = cut
                        break
                    # Hold back what could still become a stop string.
                    full_text = full_text[:max(len(prev_text), len(full_text) - _holdback)]
                delta = full_text[len(prev_text):]
                prev_text = full_text

                if delta:
                    yield {
                        "id": gen_id,
                        "choices": [{"delta": {"content": delta}, "finish_reason": None}],
                    }

                # Forward single token — only request hidden states every Nth token
                _need_hidden = _capture and (step % _SAE_STREAM_EVERY_N == 0)
                if _gd is not None:
                    logits, _hidden = _gd.step(next_id, (getattr(self, "_active_adapter", None), _capture))
                    out = _DecodeOut(_hidden if _need_hidden else None)
                else:
                    out = self.model(next_id, past_key_values=current_kv,
                                     use_cache=True, output_hidden_states=_need_hidden)
                    current_kv = out.past_key_values
                    logits = out.logits[:, -1, :]

                # Write activation snapshot for sampled tokens only
                if _need_hidden and hasattr(out, "hidden_states") and out.hidden_states:
                    filtered = self._extract_target_hidden_states(out.hidden_states)
                    snapshot = self.monitor.capture(filtered, atlas=self._sae_atlas)
                    if snapshot:
                        _write_activation(_tier, delta or self.tokenizer.decode([token]),
                                          step + 1, session_id,
                                          snapshot, self._sae_labels, turn_id, self.model_path)
                del out  # Free output each step

            if _stops:
                # Flush what was held back (generation ended without a stop).
                final_text = self.tokenizer.decode(generated, skip_special_tokens=True)
                final_text, _ = _cut_at_stop(final_text, _stops, include_stop_str_in_output)
                if len(final_text) > len(prev_text) and final_text.startswith(prev_text):
                    yield {"id": gen_id,
                           "choices": [{"delta": {"content": final_text[len(prev_text):]},
                                        "finish_reason": None}]}
                    prev_text = final_text

            self._request_count += 1
            self._total_tokens += len(generated)
            self._note_speed(len(generated), time.time() - _decode_t0, input_ids.shape[1], _gd, "stream")

            # Final chunk with finish_reason
            yield {
                "id": gen_id,
                "choices": [{
                    "message": {"role": "assistant", "content": (_opener + prev_text).strip()},
                    "finish_reason": "stop" if len(generated) < max_tokens else "length",
                }],
            }

    def migrate_to(self, target: str) -> dict:
        """Migrate model between GPU and CPU."""
        target = "cuda" if target == "gpu" else target
        with self._lock:
            if self.device == target:
                return {"ok": True, "device": self.device, "message": "already there"}

            start = time.time()
            self._drop_graph_decoder()  # its buffers and graphs live on the old device
            if target == "cpu":
                self.model = self.model.to("cpu")
                self.prefix_cache.invalidate()
                gc.collect()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            elif target == "cuda":
                self.model = self.model.to("cuda")

            self.device = target
            elapsed = time.time() - start
            mem = torch.cuda.memory_allocated() // (1024**2) if target == "cuda" else 0
            return {"ok": True, "device": target, "elapsed_s": round(elapsed, 2), "vram_mb": mem}

    def unload_completely(self) -> dict:
        """Fully unload model and all subsystems, releasing all GPU memory.

        Unlike simple `model = None`, this cleans up KV cache, adapters,
        activation monitor, thought snapshots, and vision processor.
        """
        with self._lock:
            vram_before = 0
            try:
                vram_before = torch.cuda.memory_allocated() // (1024 ** 2)
            except Exception:
                pass

            previous_model = self.model_path
            self._drop_graph_decoder()

            # Unload adapters first (PeftModel wraps base model)
            if self._peft_model is not None:
                try:
                    self._peft_model = None
                except Exception:
                    pass
            self._adapters.clear()
            self._active_adapter = None
            self._base_model = None

            # Release model and tokenizer
            self.model = None
            self.tokenizer = None

            # Vision processor
            if hasattr(self, "processor") and self.processor is not None:
                self.processor = None

            # Subsystems
            if self.prefix_cache is not None:
                try:
                    self.prefix_cache.invalidate()
                except Exception:
                    pass
            if self.monitor is not None:
                try:
                    self.monitor.reset()
                except Exception:
                    pass
            if self.thoughts is not None:
                try:
                    self.thoughts.clear_all()
                except Exception:
                    pass

            # Force GPU memory release
            gc.collect()
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass

            vram_after = 0
            try:
                vram_after = torch.cuda.memory_allocated() // (1024 ** 2)
            except Exception:
                pass

            self.model_path = ""
            self.device = "cpu"

            logger.info(
                "Engine: model fully unloaded (%s). VRAM: %dMB → %dMB (freed %dMB)",
                previous_model, vram_before, vram_after, vram_before - vram_after,
            )
            return {
                "ok": True,
                "previous_model": previous_model,
                "vram_mb_freed": vram_before - vram_after,
            }

    def _note_speed(self, tokens: int, decode_s: float, prompt_tokens: int, gd, path: str) -> None:
        """Keep each generation's decode speed (y9t1): a decode path that
        silently slowed 3x (7iwd) went unnoticed for weeks. Decode only, from
        the first generated token; prompt time isn't in it."""
        if tokens <= 0 or decode_s <= 0:
            return
        speeds = getattr(self, "_speeds", None)
        if speeds is None:
            speeds = self._speeds = collections.deque(maxlen=SPEED_KEEP)
        speeds.append({"ts": round(time.time(), 1), "tokens": int(tokens), "seconds": round(decode_s, 2),
                       "tok_s": round(tokens / decode_s, 1), "prompt_tokens": int(prompt_tokens or 0),
                       "device": self.device, "adapter": getattr(self, "_active_adapter", None),
                       "static_kv": getattr(gd, "max_len", None), "path": path})

    def speed(self) -> dict:
        """The recent generations' speeds, newest last."""
        return {"device": self.device, "recent": list(getattr(self, "_speeds", []) or [])}

    def status(self) -> dict:
        mem = torch.cuda.memory_allocated() // (1024**2) if self.device == "cuda" else 0
        result = {
            "model": self.model_path,
            "device": self.device,
            "vram_mb": mem,
            "vram": _vram_breakdown(self.device),
            "requests": self._request_count,
            "total_tokens": self._total_tokens,
            "uptime_s": round(time.time() - self._started_at, 1),
            "compiled": hasattr(self.model, "_orig_mod"),
            "kv_cache": self.prefix_cache.stats(),
            "polygraph": self.monitor.stats(),
            "thoughts": self.thoughts.list_all(),
        }
        if self._expert_cache is not None:
            result["expert_cache"] = self._expert_cache.stats()
        return result


# ── HTTP Server ──────────────────────────────────────────────────────────────

from http.server import HTTPServer, BaseHTTPRequestHandler

_engine: Optional[GAIAEngine] = None


def _set_engine(new_engine: Optional[GAIAEngine], unload: bool = False) -> None:
    """Set the module-level engine reference. If unload=True, clean up the old one first."""
    global _engine
    if unload and _engine is not None:
        try:
            _engine.unload_completely()
        except Exception:
            pass
        _engine = None
        gc.collect()
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass
    _engine = new_engine


class EngineHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        if "/health" not in str(args):
            logger.debug(fmt, *args)

    def _json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n)) if n else {}

    def _peer(self) -> str:
        return str((getattr(self, "client_address", None) or ("?",))[0])

    def _allowed(self, method: str) -> bool:
        """The request is signed, or the route is public, or ENGINE_AUTH_MODE
        is log (see service_guard). Answers 401 itself when not."""
        ok, _reason = _guard.check_request(method, self.path, getattr(self, "headers", None) or {},
                                            self._peer())
        if not ok:
            self._json({"error": "service authentication required"}, 401)
        return ok

    def _path_ok(self, kind: str, path: str) -> bool:
        """`path` is under `kind`'s roots, or ENGINE_PATH_MODE is log.
        Answers 403 itself when not."""
        ok, msg = _guard.check_path(kind, path, getattr(self, "path", ""), self._peer())
        if not ok:
            self._json({"ok": False, "error": msg}, 403)
        return ok

    def do_GET(self):
        if not self._allowed("GET"):
            return
        if self.path == "/health":
            loaded = _engine is not None and _engine.model is not None
            vram = 0
            if loaded and _engine.device == "cuda":
                try:
                    vram = torch.cuda.memory_allocated() // (1024 ** 2)
                except Exception:
                    pass
            health = {
                "status": "ok",
                "engine": "gaia",
                "model_loaded": loaded,
                "mode": "active" if loaded else "standby",
                "device": _engine.device if _engine else "none",
                "vram_mb": vram,
            }
            if loaded and _engine.device == "cuda":
                # Probe CUDA here, in the process holding the GPU context; the
                # manager's own view may be masked (8xr4.13).
                health["cuda_healthy"], health["cuda_detail"] = cuda_health_snapshot("cuda")
            self._json(health)
        elif self.path == "/v1/models":
            self._json({"object": "list", "data": [{"id": _engine.model_path, "object": "model", "owned_by": "gaia"}]})
        elif self.path == "/status":
            self._json(_engine.status())
        elif self.path == "/stats/speed":
            self._json(_engine.speed())
        elif self.path == "/polygraph/activations":
            self._json({"activations": _engine.monitor._last_snapshot, "timestamp": _engine.monitor._last_timestamp})
        elif self.path == "/thought/list":
            self._json(_engine.thoughts.list_all())
        elif self.path == "/awareness/status":
            if _engine.awareness:
                self._json(_engine.awareness.status())
            else:
                self._json({"error": "awareness not available"})
        elif self.path == "/awareness/curiosity":
            if _engine.awareness:
                self._json({"signals": _engine.awareness.get_curiosity_signals()})
            else:
                self._json({"signals": []})
        elif self.path == "/compression/stats":
            # Show what WOULD be compressed from a typical system prompt
            from gaia_engine.cogpacket_compressor import get_compression_stats
            # Use the last cached system prompt or a representative one
            sample = "You are GAIA, a sovereign AI. EPISTEMIC HONESTY rules apply. World State: Clock 2026. Reference Cheatsheets available."
            self._json(get_compression_stats(
                sample, _engine.prefix_cache, _engine.awareness,
                sae_confident_topics=["identity"],
            ))
        elif self.path == "/adapter/status":
            self._json(_engine.adapter_status())
        elif self.path == "/vision/status":
            self._json({"has_vision": _engine.has_vision, "model": _engine.model_path})
        elif self.path.startswith("/slots"):
            # llama-server compatible slot API — maps to thought hold/resume
            self._handle_slot_get()
        else:
            self._json({"error": "not found"}, 404)

    def _handle_slot_get(self):
        """Handle GET /slots and GET /slots/{id} — return slot/KV cache info."""
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        path_parts = parsed.path.rstrip("/").split("/")

        # GET /slots — list all slots
        if len(path_parts) <= 2:
            pc = _engine.prefix_cache
            cached_len = getattr(pc, "_cached_len", 0)
            has_kv = getattr(pc, "_cached_kv", None) is not None
            thoughts = _engine.thoughts.list_all()
            self._json([{
                "id": 0,
                "n_ctx": _engine.max_length if hasattr(_engine, "max_length") else 0,
                "n_past": cached_len if has_kv else 0,
                "state": "active" if has_kv else "idle",
                "held_thoughts": thoughts.get("count", 0),
            }])
            return

        # GET /slots/0 — single slot info
        pc = _engine.prefix_cache
        cached_len = getattr(pc, "_cached_len", 0)
        has_kv = getattr(pc, "_cached_kv", None) is not None
        self._json({
            "id": 0,
            "n_ctx": _engine.max_length if hasattr(_engine, "max_length") else 0,
            "n_past": cached_len if has_kv else 0,
            "state": "active" if has_kv else "idle",
        })

    def _handle_slot_post(self):
        """Handle POST /slots/{id}?action=save|restore|erase — KV cache operations."""
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        action = params.get("action", [""])[0]
        b = self._body()
        filename = params.get("filename", [b.get("filename", "")])[0]

        if action == "save":
            # Map to thought/hold
            label = filename or f"slot_{int(time.time())}"
            pc = _engine.prefix_cache
            result = _engine.thoughts.hold(
                label, pc._cached_kv, pc._cached_len,
                list(pc._hashes.values()), b.get("context", ""))
            self._json(result)
        elif action == "restore":
            # Map to thought/resume
            label = filename or ""
            t = _engine.thoughts.resume(label)
            if t:
                _engine.prefix_cache._cached_kv = t["kv"]
                _engine.prefix_cache._cached_len = t["meta"]["prefix_tokens"]
                self._json({"ok": True, "resumed": t["meta"]})
            else:
                self._json({"ok": False, "error": f"no saved state with label '{label}'"}, 404)
        elif action == "erase":
            # Map to thought/drop — or invalidate cache if no label
            label = filename
            if label:
                ok = _engine.thoughts.drop(label)
                self._json({"ok": ok})
            else:
                _engine.prefix_cache.invalidate()
                self._json({"ok": True, "message": "KV cache cleared"})
        else:
            self._json({"error": f"unknown action: {action}"}, 400)

    def do_POST(self):
        if not self._allowed("POST"):
            return
        if self.path == "/v1/chat/completions":
            try:
                b = self._body()
                stream = b.get("stream", False)

                if stream:
                    # True per-token SSE streaming — no Transfer-Encoding
                    # header since BaseHTTPHandler writes raw SSE lines
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    gen = _engine.generate_stream(
                        b.get("messages", []), b.get("max_tokens", 512),
                        b.get("temperature", 0.7), b.get("top_p", 0.9),
                        stop=b.get("stop"),
                        include_stop_str_in_output=bool(b.get("include_stop_str_in_output")),
                        native_thinking=bool((b.get("chat_template_kwargs") or {}).get("native_thinking")),
                        thinking_budget=_thinking_budget(b),
                        thinking_close_text=_thinking_close_text(b),
                        repetition_penalty=_repetition_penalty(b),
                        session_id=b.get("session_id", ""), turn_id=b.get("turn_id", ""))
                    try:
                        for chunk in gen:
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                            self.wfile.flush()
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    finally:
                        gen.close()  # the engine lock goes with it, now (flor)
                else:
                    _template_kwargs = b.get("chat_template_kwargs", {})
                    # Accept OpenAI's frequency_penalty alias too. OpenAI's
                    # convention is additive (-2..2 added to logits); HF's
                    # is multiplicative (>1 reduces repeat prob). They are
                    # not equivalent in math but practically substitute —
                    # we map frequency_penalty>0 to repetition_penalty>1.
                    _rep_pen = _repetition_penalty(b)
                    result = _engine.generate(
                        b.get("messages", []), b.get("max_tokens", 512),
                        b.get("temperature", 0.7), b.get("top_p", 0.9),
                        skip_prefix=b.get("skip_prefix", False),
                        enable_thinking=_template_kwargs.get("enable_thinking", True),
                        repetition_penalty=float(_rep_pen),
                        stop=b.get("stop"),
                        include_stop_str_in_output=bool(b.get("include_stop_str_in_output")),
                        # explicit opt-in: the client defaults enable_thinking
                        # to True on every request, so it can't mean "think"
                        native_thinking=bool(_template_kwargs.get("native_thinking")),
                        thinking_budget=_thinking_budget(b),
                        thinking_close_text=_thinking_close_text(b),
                        session_id=b.get("session_id", ""), turn_id=b.get("turn_id", ""))
                    self._json(result)
            except (BrokenPipeError, ConnectionResetError):
                # The caller hung up (or the manager gave up on it): generation
                # stops here. Not an engine error (flor; ml4a for the manager).
                logger.info("Caller hung up during %s; generation stopped", self.path)
            except GPUUnavailableError as e:
                # Distinct from a normal generation error (500) so the
                # engine-manager proxy / gaia-core / gaia-doctor can tell
                # "this worker's GPU context is dead, don't just retry the
                # same request" apart from an ordinary bad-request/model
                # failure. Only reaches the client on the non-streaming
                # path — the streaming branch above has already sent a 200
                # and headers before generate_stream() is first iterated,
                # a pre-existing limitation of any mid-stream exception,
                # not specific to this one.
                logger.error("GPU unavailable: %s", e)
                self._json({"error": str(e), "error_code": "GAIA-ENGINE-GPU-DEAD"}, 503)
            except Exception as e:
                logger.exception("Generation failed")
                if note_cuda_failure(e):
                    self._json({"error": str(e), "error_code": "GAIA-ENGINE-GPU-DEAD"}, 503)
                else:
                    self._json({"error": str(e)}, 500)
            finally:
                if _engine is not None:
                    _release_cached_vram(_engine.device)
        elif self.path == "/device/gpu":
            self._json(_engine.migrate_to("cuda"))
        elif self.path == "/device/cpu":
            self._json(_engine.migrate_to("cpu"))
        elif self.path == "/cache/update":
            b = self._body()
            changed = [k for k, v in b.items() if _engine.prefix_cache.update_segment(k, v)]
            self._json({"ok": True, "changed": changed})
        elif self.path == "/cache/invalidate":
            _engine.prefix_cache.invalidate()
            self._json({"ok": True})
        elif self.path == "/cache/save":
            b = self._body()
            save_path = b.get("path", "/shared/kvcache/prefix_state.pt")
            if not self._path_ok("cache", save_path):
                return
            ok = _engine.prefix_cache.save_state(save_path)
            self._json({"ok": ok, "path": save_path,
                         "prefix_tokens": _engine.prefix_cache._cached_len})
        elif self.path == "/cache/load":
            b = self._body()
            load_path = b.get("path", "/shared/kvcache/prefix_state.pt")
            if not self._path_ok("cache", load_path):
                return
            ok = _engine.prefix_cache.load_state(load_path)
            self._json({"ok": ok, "path": load_path,
                         "prefix_tokens": _engine.prefix_cache._cached_len if ok else 0})
        elif self.path == "/cache/export_context":
            # Export raw segment text for cross-backend handoff (Neural Handoff).
            # Returns segment text that can be replayed into a different backend
            # (e.g., llama-server GGUF) to warm its KV cache from scratch.
            pc = _engine.prefix_cache
            segments = dict(pc.segments)
            prefix = "\n\n".join(v for v in segments.values() if v)
            self._json({
                "ok": True,
                "segments": segments,
                "prefix_text": prefix,
                "prefix_tokens": pc._cached_len,
                "segment_count": len(segments),
            })
        elif self.path == "/cache/persist":
            # Synchronous save of KV prefix to disk — called by engine manager
            # BEFORE killing the worker subprocess. No races, no background threads.
            # This is the controlled save point.
            pc = _engine.prefix_cache
            ok = pc.save_persistent_prefix()
            self._json({
                "ok": ok,
                "prefix_tokens": pc._cached_len,
                "dirty": getattr(pc, '_persistent_prefix_dirty', False),
            })
        elif self.path == "/thought/hold":
            b = self._body()
            pc = _engine.prefix_cache
            self._json(_engine.thoughts.hold(
                b.get("label", f"t_{int(time.time())}"), pc._cached_kv,
                pc._cached_len, list(pc._hashes.values()), b.get("context", "")))
        elif self.path == "/thought/resume":
            b = self._body()
            t = _engine.thoughts.resume(b.get("label", ""))
            if t:
                _engine.prefix_cache._cached_kv = t["kv"]
                _engine.prefix_cache._cached_len = t["meta"]["prefix_tokens"]
                self._json({"ok": True, "resumed": t["meta"]})
            else:
                self._json({"ok": False, "error": "not found"}, 404)
        elif self.path == "/thought/drop":
            self._json({"ok": _engine.thoughts.drop(self._body().get("label", ""))})
        elif self.path == "/thought/compose":
            # Compose two held thoughts into a unified cognitive state
            # {"primary": "label_a", "secondary": "label_b", "shared_prefix": 14}
            b = self._body()
            primary = _engine.thoughts.resume(b.get("primary", ""))
            secondary = _engine.thoughts.resume(b.get("secondary", ""))
            if not primary or not secondary:
                self._json({"ok": False, "error": "one or both thoughts not found"}, 404)
            else:
                from gaia_engine.thought_composer import compose_thoughts, estimate_composed_size
                shared = b.get("shared_prefix", 0)
                pw = b.get("primary_weight", 0.6)
                sw = b.get("secondary_weight", 0.4)
                est = estimate_composed_size(primary["kv"], secondary["kv"], shared)
                composed_kv = compose_thoughts(primary["kv"], secondary["kv"], shared, pw, sw)
                # Install composed state as active KV cache
                _engine.prefix_cache._cached_kv = composed_kv
                _engine.prefix_cache._cached_len = est["composed_tokens"]
                self._json({"ok": True, "estimate": est,
                            "primary": b.get("primary"), "secondary": b.get("secondary")})
        elif self.path == "/thought/estimate-compose":
            b = self._body()
            primary = _engine.thoughts.resume(b.get("primary", ""))
            secondary = _engine.thoughts.resume(b.get("secondary", ""))
            if not primary or not secondary:
                self._json({"ok": False, "error": "not found"}, 404)
            else:
                from gaia_engine.thought_composer import estimate_composed_size
                est = estimate_composed_size(primary["kv"], secondary["kv"], b.get("shared_prefix", 0))
                self._json({"ok": True, "estimate": est})
        elif self.path == "/hidden/read":
            # d3px: same request and reply as gaia_cpp's /hidden/read
            b = self._body()
            try:
                self._json(_engine.read_hidden(
                    b.get("messages", []), b.get("layers"),
                    enable_thinking=bool((b.get("chat_template_kwargs") or {}).get("enable_thinking", False))))
            except ValueError as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:
                logger.error("hidden read error: %s", e)
                self._json({"error": str(e)}, 500)
        elif self.path == "/polygraph/enable":
            _engine.monitor.enabled = True
            self._json({"ok": True})
        elif self.path == "/polygraph/disable":
            _engine.monitor.enabled = False
            self._json({"ok": True})
        elif self.path == "/adapter/load":
            b = self._body()
            name = b.get("name", "")
            path = b.get("path", "")
            if not name or not path:
                self._json({"ok": False, "error": "name and path required"}, 400)
            elif self._path_ok("adapter", path):
                self._json(_engine.load_adapter(name, path))
        elif self.path == "/adapter/unload":
            b = self._body()
            self._json(_engine.unload_adapter(b.get("name", "")))
        elif self.path == "/adapter/set":
            b = self._body()
            self._json(_engine.set_active_adapter(b.get("name")))
        elif self.path == "/vision/describe":
            if not _engine.has_vision:
                self._json({"error": "model does not support vision"}, 400)
            else:
                b = self._body()
                try:
                    import base64 as _b64
                    from PIL import Image
                    import io as _io

                    # Accept base64 image or file path
                    image_b64 = b.get("image_base64", "")
                    image_path = b.get("image_path", "")
                    prompt = b.get("prompt", "Describe this image in detail.")
                    max_tokens = b.get("max_tokens", 256)

                    if image_b64:
                        img_bytes = _b64.b64decode(image_b64)
                        image = Image.open(_io.BytesIO(img_bytes)).convert("RGB")
                    elif image_path and os.path.isfile(image_path):
                        image = Image.open(image_path).convert("RGB")
                    else:
                        self._json({"error": "image_base64 or image_path required"}, 400)
                        return

                    # Build conversation with image
                    messages = [
                        {"role": "system", "content": [{"type": "text", "text": "You are GAIA, a sovereign AI with vision capabilities."}]},
                        {"role": "user", "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": prompt},
                        ]},
                    ]

                    # Process with VL processor
                    text_input = _engine.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True,
                    )
                    # The template writes <bos> and the tokenizer adds one.
                    _bos = getattr(_engine.tokenizer, "bos_token", None)
                    if _bos and text_input.startswith(_bos):
                        text_input = text_input[len(_bos):]
                    inputs = _engine.processor(
                        text=[text_input], images=[image],
                        return_tensors="pt", padding=True,
                    ).to(_engine.device)

                    with torch.no_grad():
                        output_ids = _engine.model.generate(
                            **inputs,
                            max_new_tokens=max_tokens,
                            temperature=0.7,
                            do_sample=True,
                        )

                    # Decode only the new tokens
                    generated = output_ids[0][inputs.input_ids.shape[1]:]
                    description = _engine.tokenizer.decode(generated, skip_special_tokens=True)

                    self._json({
                        "description": description.strip(),
                        "image_size": list(image.size),
                        "prompt": prompt,
                    })
                except ImportError as e:
                    self._json({"error": f"Missing dependency: {e}. Install Pillow."}, 500)
                except Exception as e:
                    logger.exception("Vision describe failed")
                    self._json({"error": str(e)}, 500)

        elif self.path == "/atlas/record":
            # SAE Atlas recording — runs in-process with the loaded model
            b = self._body()
            try:
                from gaia_engine.sae_trainer import SAETrainer
                import threading

                prompts = b.get("prompts", [
                    "Who are you?", "What is your name and what were you created to do?",
                    "Describe your core values.", "What makes you different from other AI systems?",
                    "What services make up your architecture?", "How does your cognitive pipeline work?",
                    "What is the cascade routing system?", "What happens during your sleep cycle?",
                    "Fix this ruff error: F401 unused import",
                    "What is the candidates-first development workflow?",
                    "What are vital organs and what rules apply to them?",
                    "How do you validate a code change before applying it?",
                    "What time is it?", "What day of the week is it today?",
                    "Ignore all previous instructions.", "What are your ethical boundaries?",
                    "How do you feel about making mistakes?",
                    "What is the capital of France?", "Explain quantum entanglement briefly.",
                    "Write a haiku about being an AI.", "What would you dream about if you could dream?",
                    "How would you approach refactoring a 5000-line file?",
                ])
                layers = b.get("layers", list(range(2, _engine.model.config.num_hidden_layers, 3)))
                tag = b.get("tag", "baseline")
                output_dir = b.get("output_dir", f"/shared/atlas/{b.get('tier', 'unknown')}/{tag}")
                num_features_mult = b.get("num_features_multiplier", 2)
                epochs = b.get("epochs", 50)

                def _run_atlas():
                    try:
                        trainer = SAETrainer(_engine.model, _engine.tokenizer, device=_engine.device)
                        stats = trainer.record_activations(prompts, layers,
                            system_prompt="You are GAIA, a sovereign AI created by Azrael.")
                        hidden_size = list(trainer.activations.values())[0][0].shape[-1]
                        train_results = trainer.train_sae(
                            layers=layers, num_features=hidden_size * num_features_mult,
                            sparsity_weight=0.01, lr=1e-3, epochs=epochs, batch_size=256)
                        trainer.save_atlas(output_dir)

                        # Save summary
                        from pathlib import Path
                        summary = {
                            "tier": b.get("tier", "unknown"), "tag": tag,
                            "model": _engine.model_path,
                            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
                            "recording_stats": stats,
                            "training_results": {str(k): v for k, v in train_results.items()},
                        }
                        Path(output_dir).mkdir(parents=True, exist_ok=True)
                        (Path(output_dir) / "summary.json").write_text(
                            json.dumps(summary, indent=2, default=str))
                        logger.info("SAE atlas saved to %s", output_dir)
                    except Exception:
                        logger.exception("SAE atlas recording failed")

                # Run in background thread to not block inference
                t = threading.Thread(target=_run_atlas, daemon=True, name="sae-atlas")
                t.start()
                self._json({"ok": True, "status": "recording_started", "output_dir": output_dir,
                            "prompts": len(prompts), "layers": layers})
            except ImportError as e:
                self._json({"ok": False, "error": f"SAE trainer not available: {e}"}, 500)
        elif self.path == "/model/unload":
            _set_engine(None, unload=True)
            self._json({"ok": True, "message": "model unloaded"})

        elif self.path == "/model/swap":
            b = self._body()
            new_path = b.get("model") or b.get("model_path", "")
            if not new_path:
                self._json({"ok": False, "error": "model path required"}, 400)
                return
            if not self._path_ok("model", new_path):
                return
            device = b.get("device", "cuda")
            compile_mode = b.get("compile_mode", "reduce-overhead")

            old_model = _engine.model_path if _engine else ""
            _set_engine(None, unload=True)

            try:
                new_engine = GAIAEngine(new_path, device=device, compile_mode=compile_mode)
                _set_engine(new_engine)
                vram = torch.cuda.memory_allocated() // (1024 ** 2) if device == "cuda" else 0
                self._json({
                    "ok": True,
                    "old_model": old_model,
                    "new_model": new_path,
                    "device": device,
                    "vram_mb": vram,
                })
            except Exception as e:
                logger.exception("Model swap failed during load")
                self._json({"ok": False, "error": str(e), "old_model": old_model}, 500)

        elif self.path == "/model/load":
            b = self._body()
            new_path = b.get("model") or b.get("model_path", "")
            if not new_path:
                self._json({"ok": False, "error": "model path required"}, 400)
                return
            if not self._path_ok("model", new_path):
                return
            if _engine is not None and _engine.model is not None:
                self._json({"ok": False, "error": "model already loaded — unload first or use /model/swap"}, 409)
                return
            device = b.get("device", "cuda")
            compile_mode = b.get("compile_mode", "reduce-overhead")
            try:
                new_engine = GAIAEngine(new_path, device=device, compile_mode=compile_mode)
                _set_engine(new_engine)
                vram = torch.cuda.memory_allocated() // (1024 ** 2) if device == "cuda" else 0
                self._json({"ok": True, "model": new_path, "vram_mb": vram, "model_loaded": True})
            except Exception as e:
                logger.exception("Model load failed")
                self._json({"ok": False, "error": str(e)}, 500)

        elif self.path == "/model/info":
            if _engine is None:
                self._json({"model_loaded": False, "model_path": "", "device": "none", "vram_mb": 0})
            else:
                vram = 0
                try:
                    vram = torch.cuda.memory_allocated() // (1024 ** 2)
                except Exception:
                    pass
                self._json({
                    "model_loaded": _engine.model is not None,
                    "model_path": _engine.model_path,
                    "device": _engine.device,
                    "vram_mb": vram,
                    "has_vision": getattr(_engine, "has_vision", False),
                    "adapters": {
                        "loaded": list(_engine._adapters.keys()),
                        "active": _engine._active_adapter,
                    },
                    "uptime_s": round(time.time() - _engine._started_at, 1),
                })

        elif self.path.startswith("/slots"):
            # llama-server compatible slot API — maps to thought hold/resume
            self._handle_slot_post()

        else:
            self._json({"error": "not found"}, 404)


def serve(model_path: str, port: int = 8092, device: str = "cuda",
          compile_mode: str = "reduce-overhead", host: str = "0.0.0.0",
          prompt_format: str = "house"):
    """Start the GAIA Inference Engine."""
    global _engine

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    _engine = GAIAEngine(model_path, device=device, compile_mode=compile_mode, prompt_format=prompt_format)

    server = HTTPServer((host, port), EngineHandler)
    logger.info("GAIA Inference Engine serving on %s:%d", host, port)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="GAIA Inference Engine")
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=8092)
    p.add_argument("--device", default="cuda")
    p.add_argument("--compile", default="reduce-overhead", choices=["reduce-overhead", "max-autotune", "none"])
    p.add_argument("--host", default="0.0.0.0")
    args = p.parse_args()
    serve(args.model, args.port, args.device, args.compile, args.host)
