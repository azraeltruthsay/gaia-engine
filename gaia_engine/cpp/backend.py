"""
gaia_engine/cpp/backend.py — GaiaCppBackendAdapter

Wraps LlamaCppBackend (C++ pybind11 extension) with:
  - Token streaming via direct write_fn callback (no daemon thread)
  - Hidden state → snapshot format compatible with _write_activation()
  - LoRA adapter load/unload matching GAIAEngine.load_adapter() interface
  - Activation stream write (same JSONL path as core.py)

Used by manager.py as the 'cpp' backend when gaia_cpp extension is available.
Falls back gracefully if the extension is missing (non-Prime tiers).
"""

import contextlib
import json
import logging
import re
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Iterator, List, Optional, Tuple

import numpy as np

from gaia_engine.config import ACTIVATION_STREAM_PATH as _ACTIVATION_STREAM_PATH
from gaia_engine.config import SAE_SAMPLE_RATE as _SAE_SAMPLE_RATE
from gaia_engine.prompt_format import safe_role

logger = logging.getLogger("GAIA.CppBackend")

try:
    from gaia_engine.cpp.gaia_cpp import LlamaCppBackend  # compiled .so
    _CPP_AVAILABLE = True
except ImportError:
    _CPP_AVAILABLE = False
    LlamaCppBackend = None  # type: ignore[assignment,misc]


def is_available() -> bool:
    return _CPP_AVAILABLE


def _snapshot_from_hidden_states(hidden_states: dict) -> dict:
    """
    Convert C++ hidden states {layer_idx: np.ndarray(n_embd,)}
    into the snapshot format that _write_activation() / SAE expect:
      {"layer_N": {"mean": float, "std": float, "l2_norm": float,
                   "top_5_indices": [int, ...], "top_5_values": [float, ...]}}
    """
    snapshot = {}
    for layer_idx, arr in hidden_states.items():
        if arr is None or arr.size == 0:
            continue
        abs_arr = np.abs(arr)
        n = len(abs_arr)
        k = min(5, n)
        top_k_idx = np.argpartition(abs_arr, -k)[-k:]
        top_k_idx = top_k_idx[np.argsort(abs_arr[top_k_idx])[::-1]]
        snapshot[f"layer_{layer_idx}"] = {
            "mean":          float(arr.mean()),
            "std":           float(arr.std()),
            "l2_norm":       float(np.linalg.norm(arr)),
            "top_5_indices": top_k_idx.tolist(),
            "top_5_values":  [round(float(abs_arr[i]), 4) for i in top_k_idx],
        }
    return snapshot


def _write_activation(tier: str, token: str, token_idx: int,
                       session_id: str, snapshot: dict) -> None:
    """Write activation JSONL matching core.py's _write_activation() format."""
    if not snapshot:
        return

    features = []
    for layer_key, layer_data in snapshot.items():
        try:
            layer_idx = int(layer_key.split("_")[1])
        except (IndexError, ValueError):
            continue
        for idx, val in zip(layer_data.get("top_5_indices", []),
                             layer_data.get("top_5_values", [])):
            features.append({
                "idx":      int(idx),
                "strength": float(val),
                "label":    f"neuron_{idx}",
                "layer":    layer_idx,
            })

    features.sort(key=lambda f: f["strength"], reverse=True)
    features = features[:10]

    line = json.dumps({
        "ts":         datetime.now(timezone.utc).isoformat(),
        "tier":       tier,
        "token":      token,
        "token_idx":  token_idx,
        "session_id": session_id or "",
        "features":   features,
    })

    try:
        with open(_ACTIVATION_STREAM_PATH, "a") as f:
            f.write(line + "\n")
    except Exception:
        pass



# Native thought (Gemma 4's channel, Qwen3's <think>) -> reasoning_content.
from gaia_engine.thoughts import split_thought_text as _split_thought_text  # noqa: E402

_CHANNEL_OPEN = "<|channel>thought\n"   # Gemma 4's thought channel, as the prompt opens it


def _reopen_thought(prompt: str, text: str) -> str:
    """The generated text with the thought marker the prompt opened put back,
    so the split sees it: <think> for ChatML, the channel for Gemma. Only the
    opener the prompt wrote: a Gemma answer once got Qwen's <think> and was
    all "thought" (8yyn)."""
    if prompt.endswith("<think>\n") and "<think>" not in text[:20]:
        return "<think>\n" + text
    if prompt.endswith(_CHANNEL_OPEN) and "<|channel>" not in text[:20]:
        return _CHANNEL_OPEN + text
    return text


def _media_bytes(part: dict) -> Optional[bytes]:
    """File bytes of an OpenAI-style image/audio content part, or None if the
    part isn't media. Accepts image_url / audio_url ({"url": ...} or a bare
    string; a data: URI or a local path, as the HF engine path does) and
    input_audio ({"data": base64, "format": ...})."""
    import base64
    ptype = part.get("type", "")
    if ptype == "input_audio":
        return base64.b64decode(part.get("input_audio", {}).get("data", ""))
    if ptype not in ("image_url", "audio_url"):
        return None
    url = part.get(ptype, "")
    if isinstance(url, dict):
        url = url.get("url", "")
    if url.startswith("data:"):
        head, _, data = url.partition(",")
        if ";base64" not in head:
            raise ValueError("data URI is not base64")
        return base64.b64decode(data)
    if url.startswith("/") and os.path.isfile(url):
        with open(url, "rb") as f:
            return f.read()
    raise ValueError(f"unsupported media url: {url[:40]}")


# ── Hearing (idr0.7.1) ───────────────────────────────────────────────────────
# Core heard at 43-48% WER in the house format with the audio first, 25% in
# Gemma 4's own format with the audio after the text (hearing test
# 2026-12-23). GAIA_AUDIO_STOCK_FORMAT=1 renders a request that carries audio
# in the stock format, audio after the text; every other request is as before.
# GAIA_AUDIO_ADAPTER names an "ear" LoRA that is on for audio requests only.

_AUDIO_PARTS = ("input_audio", "audio_url")


def _audio_stock_enabled() -> bool:
    return os.environ.get("GAIA_AUDIO_STOCK_FORMAT", "0").strip().lower() in ("1", "true", "yes", "on")


def _is_audio_part(part) -> bool:
    return isinstance(part, dict) and part.get("type", "") in _AUDIO_PARTS


def _has_audio(messages) -> bool:
    """Whether any message carries an audio part."""
    for m in messages or ():
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list) and any(_is_audio_part(p) for p in content):
            return True
    return False


def _audio_last(messages: list) -> list:
    """Messages with each one's audio parts moved after its other parts, and
    text parts trimmed, as Gemma 4's own chat template trims them (the
    measured condition: text, then the clip). Order among the audio parts, and
    among the rest, is kept, so media bytes still follow their markers."""
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            rest = [p for p in content if not _is_audio_part(p)]
            audio = [p for p in content if _is_audio_part(p)]
            parts = [{**p, "text": str(p.get("text", "")).strip()}
                     if isinstance(p, dict) and p.get("type") == "text" else p
                     for p in rest + audio]
            out.append({**m, "content": parts})
        elif isinstance(content, str):
            out.append({**m, "content": content.strip()})
        else:
            out.append(m)
    return out


def _resolve_adapter_file(spec: str) -> str:
    """GAIA_AUDIO_ADAPTER as an adapter.gguf path: a file, a directory holding
    adapter.gguf, or a bare name under GAIA_AUDIO_ADAPTER_ROOT
    (/models/lora_adapters, then its tier1_global/). "" if none is found."""
    spec = (spec or "").strip()
    if not spec:
        return ""
    if os.sep in spec or spec.startswith("."):
        cands = [spec]
    else:
        root = os.environ.get("GAIA_AUDIO_ADAPTER_ROOT", "/models/lora_adapters")
        cands = [os.path.join(root, spec), os.path.join(root, "tier1_global", spec)]
    for c in cands:
        f = os.path.join(c, "adapter.gguf") if os.path.isdir(c) else c
        if os.path.isfile(f):
            return f
    return ""


# ── Ears by kind of sound (idr0.7.2) ─────────────────────────────────────────
# The speech ear halves her transcription error but makes her hear speech in
# a dog, rain or a tone. So each audio request is first classified
# (gaia_engine.audio_detect: speech / music / other / silence) and gets the
# ear mapped to that kind, or none. GAIA_AUDIO_EARS="speech=<name|dir|file>
# [,music=...]"; GAIA_AUDIO_ADAPTER is the same as speech=<it>.
# GAIA_AUDIO_DETECT=0 skips the detector: the speech ear on every audio
# request, as f06d381 did (for A/B runs).

_EAR_LABELS = ("speech", "music", "other", "silence")
_MAJORITY = 2.0 / 3.0   # several clips: one kind must hold 2/3 of the audio


def _parse_ears(ears: str, alias: str = "") -> dict:
    """GAIA_AUDIO_EARS (+ GAIA_AUDIO_ADAPTER as speech=) -> {label: spec}.
    Unknown labels and empty entries are skipped with a warning; an explicit
    speech= in GAIA_AUDIO_EARS wins over the alias."""
    out: dict = {}
    for item in (ears or "").split(","):
        item = item.strip()
        if not item:
            continue
        label, sep, spec = item.partition("=")
        label, spec = label.strip().lower(), spec.strip()
        if not sep or label not in _EAR_LABELS or not spec:
            logger.warning("gaia_cpp: GAIA_AUDIO_EARS entry %r ignored (want <label>=<adapter>, "
                           "label one of %s)", item, ", ".join(_EAR_LABELS))
            continue
        out[label] = spec
    alias = (alias or "").strip()
    if alias:
        if "speech" in out and out["speech"] != alias:
            logger.warning("gaia_cpp: GAIA_AUDIO_ADAPTER=%r ignored: GAIA_AUDIO_EARS names speech=%r",
                           alias, out["speech"])
        out.setdefault("speech", alias)
    return out


def _ears_configured() -> bool:
    return bool(os.environ.get("GAIA_AUDIO_EARS", "").strip() or os.environ.get("GAIA_AUDIO_ADAPTER", "").strip())


def _detect_enabled() -> bool:
    return os.environ.get("GAIA_AUDIO_DETECT", "1").strip().lower() not in ("0", "false", "no", "off")


def _audio_clips(messages) -> list:
    """Bytes of every audio part, in order (undecodable parts skipped)."""
    clips = []
    for m in messages or ():
        content = m.get("content") if isinstance(m, dict) else None
        if not isinstance(content, list):
            continue
        for p in content:
            if _is_audio_part(p):
                try:
                    data = _media_bytes(p)
                except Exception:   # noqa: BLE001 - a bad part hears nothing here
                    data = None
                if data:
                    clips.append(data)
    return clips


_DETECT_CACHE: "dict" = {}
_DETECT_CACHE_MAX = 32


def _classify_clip(data: bytes):
    """audio_detect's reading of one clip, cached by content: the note and
    the ear choice read the same clip in one request (idr0.7.3)."""
    import hashlib
    key = hashlib.sha1(data).hexdigest()
    hit = _DETECT_CACHE.get(key)
    if hit is not None:
        return hit
    from gaia_engine import audio_detect
    d = audio_detect.classify_audio(data)
    if len(_DETECT_CACHE) >= _DETECT_CACHE_MAX:
        _DETECT_CACHE.pop(next(iter(_DETECT_CACHE)))
    _DETECT_CACHE[key] = d
    return d


# idr0.7.3: on a clip with sound but no speech she said 'Silence.' (7702 of
# 7800 ESC-50 samples); neither she nor the base model recognises such
# sounds. The detector knows the clip isn't silent, so its reading goes next
# to the clip as a plain fact; she does the interpreting. GAIA_AUDIO_NOTE=1
# adds it (default off).
_HEARING_NOTE = "(Measured in this clip: sound is present, not speech, and it isn't silence.)"


def _note_enabled() -> bool:
    return os.environ.get("GAIA_AUDIO_NOTE", "0").strip().lower() in ("1", "true", "yes", "on")


def _with_hearing_note(messages: list) -> list:
    """Messages with the detector's reading added, as a text part, to each
    message whose audio is music or other sound (not speech, not silence)."""
    if not _note_enabled():
        return messages
    out = []
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list) and any(_is_audio_part(p) for p in content):
            dets = []
            for p in content:
                if _is_audio_part(p):
                    try:
                        data = _media_bytes(p)
                    except Exception:   # noqa: BLE001
                        data = None
                    if data:
                        d = _classify_clip(data)
                        if d.duration_s > 0 and d.confidence > 0:   # an undecodable clip says nothing
                            dets.append(d)
            label, _ = _route_label(dets) if dets else ("", "")
            if label in ("music", "other"):
                rest = [q for q in content if not _is_audio_part(q)]
                audio = [q for q in content if _is_audio_part(q)]
                m = {**m, "content": rest + [{"type": "text", "text": _HEARING_NOTE}] + audio}
        out.append(m)
    return out


def _route_label(detections: list) -> tuple:
    """(label, reason) for a request's clips: the one clip's label, or the
    label holding >= 2/3 of the audio by duration; 'mixed' (no ear) if none
    does. Undecodable clips count as 'other'."""
    if not detections:
        return "other", "no decodable audio"
    if len(detections) == 1:
        return detections[0].label, "one clip"
    dur: dict = {}
    for d in detections:
        dur[d.label] = dur.get(d.label, 0.0) + max(d.duration_s, 0.0)
    total = sum(dur.values())
    if total <= 0:
        return "other", "no decodable audio"
    label, held = max(dur.items(), key=lambda kv: kv[1])
    share = held / total
    if share >= _MAJORITY:
        return label, f"{len(detections)} clips, {label} {share:.0%} of the audio"
    parts = ", ".join(f"{k} {v / total:.0%}" for k, v in sorted(dur.items(), key=lambda kv: -kv[1]))
    return "mixed", f"{len(detections)} clips, no kind holds 2/3 ({parts})"


# yj81.1: the session this thread is generating for, so abort_request(session)
# stops that conversation's reply and nobody else's.
_req_tag = threading.local()
# yj81: this thread's last native call's timing (see _call), for the trace.
_req_time = threading.local()


def _session_tagged(method):
    """Bind the method's session_id to the generations it starts."""
    import functools
    import inspect
    sig = inspect.signature(method)

    @functools.wraps(method)
    def run(self, *args, **kwargs):
        try:
            sid = str(sig.bind(self, *args, **kwargs).arguments.get("session_id") or "")
        except TypeError:
            sid = ""
        prev = getattr(_req_tag, "tag", "")
        _req_tag.tag = sid
        try:
            return method(self, *args, **kwargs)
        finally:
            _req_tag.tag = prev
    return run


def _native_call(fn, *args, **kwargs):
    """fn(*args), with this thread's session bound to the generation it starts."""
    tag = getattr(_req_tag, "tag", "")
    bind = getattr(getattr(fn, "__self__", None), "bind_request", None) if tag else None
    if bind is None:
        return fn(*args, **kwargs)
    bind(tag)
    try:
        return fn(*args, **kwargs)
    finally:
        bind("")   # a call that failed before starting leaves no tag behind


def _finish_reason(result) -> str:
    """'abort' when abort_generation() cut the reply short (yj81.1), so a
    caller can tell a partial reply from a finished one."""
    return "abort" if getattr(result, "aborted", False) else "stop"


class GaiaCppBackendAdapter:
    """
    In-process GGUF backend using gaia_cpp C++ extension.

    Provides HTTP-server-like methods that manager.py calls instead of
    proxying to a llama-server subprocess. Same external behavior, zero
    subprocess overhead, full hidden state access.

    Activation stream: writes to /logs/activation_stream.jsonl every
    GAIA_SAE_SAMPLE_RATE tokens during generation (same file as core.py).
    """

    def __init__(
        self,
        model_path: str,
        n_gpu_layers: int = 0,
        n_ctx: int = 4096,
        n_threads: int = 8,
        capture_layers: Optional[List[int]] = None,
        tier: str = "prime",
        prompt_format: str = "house",
        n_threads_batch: int = -1,
    ):
        from gaia_engine.prompt_format import normalize
        self.prompt_format = normalize(prompt_format)
        if not _CPP_AVAILABLE:
            raise RuntimeError("gaia_cpp C++ extension not available in this environment")

        self.model_path = model_path
        self.tier = tier
        self.n_gpu_layers = n_gpu_layers

        logger.info(
            "Loading GGUF via gaia_cpp: %s (gpu_layers=%d, ctx=%d, threads=%d, batch threads=%s)",
            model_path, n_gpu_layers, n_ctx, n_threads,
            n_threads_batch if n_threads_batch > 0 else "same",
        )

        # Create C++ backend with empty capture layers initially. ojwf: the
        # prompt-read thread count is separate since the b11804 build; frlp:
        # GAIA_CPP_KV_TYPE sets the KV cache precision (f16 default, q8_0
        # halves it). Older extensions take fewer arguments: drop from the end.
        # GAIA_CPP_KV_TYPE_GPU applies when layers are on the GPU (VRAM is the
        # scarce one there); GAIA_CPP_KV_TYPE otherwise / as the fallback.
        kv_type = ((os.environ.get("GAIA_CPP_KV_TYPE_GPU") if n_gpu_layers else None)
                   or os.environ.get("GAIA_CPP_KV_TYPE", "f16") or "f16")
        # 995m.1: GAIA_CPP_SLOTS requests decoded together (1 = one at a time,
        # today's path). Each slot gets the full n_ctx in a shared cache.
        # GAIA_CPP_SLOTS_GPU applies when layers are on the GPU, like the KV type.
        try:
            slots = max(1, int(((os.environ.get("GAIA_CPP_SLOTS_GPU") if n_gpu_layers else None)
                                or os.environ.get("GAIA_CPP_SLOTS", "1")) or 1))
        except ValueError:
            slots = 1
        args = [model_path, n_gpu_layers, [], n_ctx, n_threads, n_threads_batch, kv_type]
        if slots > 1:
            args.append(slots)
        while True:
            try:
                self._backend = LlamaCppBackend(*args)
                break
            except TypeError:
                if len(args) <= 5:
                    raise
                if len(args) == 8:
                    logger.warning("gaia_cpp: GAIA_CPP_SLOTS=%d ignored (extension predates it)", slots)
                if len(args) == 7 and kv_type != "f16":
                    logger.warning("gaia_cpp: GAIA_CPP_KV_TYPE=%s ignored (extension predates it)", kv_type)
                args.pop()
        self.slots = (self._backend.n_slots() if hasattr(self._backend, "n_slots") else 1)
        # The manager's streaming route lets this many in at once (995m.3).
        self.stream_gate = threading.BoundedSemaphore(self.slots) if self.slots > 1 else None
        if self.slots > 1:
            logger.info("gaia_cpp: %d slots: requests are decoded together", self.slots)
        if hasattr(self._backend, "kv_type"):
            logger.info("gaia_cpp: KV cache %s", self._backend.kv_type())

        # Resolve capture layers based on actual model depth
        n_layers = self._backend.n_layer()
        if capture_layers is not None:
            resolved = capture_layers
        else:
            resolved = (
                [0]
                + list(range(_SAE_SAMPLE_RATE, n_layers - 1, _SAE_SAMPLE_RATE))
                + [n_layers - 1]
            )
        self._backend.set_capture_layers(resolved)
        self.capture_layers = resolved

        logger.info(
            "gaia_cpp ready: %d layers, embd=%d, capture=%s",
            n_layers, self._backend.n_embd(), resolved,
        )

        self._request_lock = threading.Lock()  # single active request guard
        self._inflight = 0                     # 995m.1: generations running (slots > 1)
        self._inflight_lock = threading.Lock()
        self._kv_last: dict = {}  # last kv_stats read, served while a request runs
        self._lora_path: Optional[str] = None

        # d12t: KV reuse between requests (prefix reuse + in-memory
        # snapshots). GAIA_CPP_PREFIX_REUSE=0 restores the old stateless
        # behaviour; GAIA_CPP_KV_SNAPSHOTS sets the snapshot slots;
        # GAIA_CPP_SNAPSHOT_MIN_TOKENS the shortest prompt read kept (ojwf);
        # GAIA_CPP_KV_BASELINE names a saved state to load at start.
        self._kv_control = hasattr(self._backend, "kv_stats")  # older .so: no KV API
        self._last_prompt = ""      # gqqd: the last text prompt (fallback)
        self._context_prompt = ""   # gqqd: the last conversation turn's prompt
        self._ctx_local = threading.local()
        if self._kv_control:
            reuse = os.environ.get("GAIA_CPP_PREFIX_REUSE", "1") != "0"
            self._backend.set_prefix_reuse(reuse)
            self._backend.set_snapshot_slots(int(os.environ.get("GAIA_CPP_KV_SNAPSHOTS", "2")))
            if hasattr(self._backend, "set_snapshot_min_tokens"):  # ojwf, older .so lacks it
                self._backend.set_snapshot_min_tokens(
                    int(os.environ.get("GAIA_CPP_SNAPSHOT_MIN_TOKENS", "128")))
            baseline = os.environ.get("GAIA_CPP_KV_BASELINE", "")
            if reuse and baseline and os.path.exists(baseline):
                n = self._backend.load_state(baseline)
                if n:
                    logger.info("gaia_cpp: KV baseline loaded from %s (%d tokens)", baseline, n)
                else:
                    logger.warning("gaia_cpp: could not load KV baseline %s; starting cold", baseline)
            logger.info("gaia_cpp: prefix reuse %s, %d snapshot slot(s)",
                        "on" if reuse else "off", self._backend.kv_stats()["snapshot_slots"])
        else:
            logger.info("gaia_cpp: extension predates KV control (d12t); every request reads its full prompt")

        # frlp: images and audio. GAIA_CPP_MMPROJ names the projector GGUF
        # exported from the same weights as the model; GAIA_CPP_IMAGE_TOKENS
        # pins every image to that many tokens (Gemma 4 12B: 280, as its HF
        # processor does; 0 = the projector's own default).
        self._media_marker = ""
        mmproj = os.environ.get("GAIA_CPP_MMPROJ", "")
        if mmproj:
            if not hasattr(self._backend, "load_mmproj"):
                logger.warning("gaia_cpp: GAIA_CPP_MMPROJ set, but this extension predates media support")
            elif not os.path.exists(mmproj):
                logger.warning("gaia_cpp: projector %s not found; text only", mmproj)
            else:
                err = self._backend.load_mmproj(mmproj, int(os.environ.get("GAIA_CPP_IMAGE_TOKENS", "0")))
                if err:
                    logger.warning("gaia_cpp: projector not loaded (%s); text only", err)
                else:
                    self._media_marker = self._backend.media_marker()
                    info = self._backend.media_info()
                    logger.info("gaia_cpp: projector %s (vision=%s, audio=%s)",
                                mmproj, info["vision"], info["audio"])

        # idr0.7.1: hearing. Both off by default (today's behaviour exactly).
        # idr0.7.2: ears by kind of sound (GAIA_AUDIO_EARS; GAIA_AUDIO_ADAPTER
        # = speech=). Nothing is loaded and no detector runs unless one is set.
        self._audio_stock = _audio_stock_enabled()
        self._ear_id = -1
        self._ear_path = ""
        self._ears: dict = {}
        self._ear_paths: dict = {}
        for label, spec in _parse_ears(os.environ.get("GAIA_AUDIO_EARS", ""),
                                       os.environ.get("GAIA_AUDIO_ADAPTER", "")).items():
            self._load_ear(spec, label)

        # ojwf: MTP speculative decoding. GAIA_CPP_MTP_DRAFT names a draft
        # "assistant" GGUF made for this model (Gemma 4 12B:
        # google/gemma-4-12B-it-assistant); GAIA_CPP_MTP_N is the draft length.
        # Output follows the same distribution as without it; only speed changes.
        self._mtp_last: dict = {}
        draft = os.environ.get("GAIA_CPP_MTP_DRAFT", "")
        if draft:
            if not hasattr(self._backend, "enable_mtp"):
                logger.warning("gaia_cpp: GAIA_CPP_MTP_DRAFT set, but this extension predates MTP")
            elif not os.path.exists(draft):
                logger.warning("gaia_cpp: MTP draft %s not found; running without MTP", draft)
            else:
                err = self._backend.enable_mtp(draft, int(os.environ.get("GAIA_CPP_MTP_N", "3")))
                if err:
                    logger.warning("gaia_cpp: MTP not enabled (%s)", err)
                else:
                    logger.info("gaia_cpp: MTP on, draft %s, n_max %s", draft,
                                self._backend.mtp_stats()["n_max"])

    # ── Health ────────────────────────────────────────────────────────────────

    def health(self) -> dict:
        return {
            "status":    "ok",
            "backend":   "cpp",
            "model":     self.model_path,
            "n_layer":   self._backend.n_layer(),
            "n_embd":    self._backend.n_embd(),
            "n_vocab":   self._backend.n_vocab(),
            "has_gpu":   self._backend.has_gpu(),
            "tier":      self.tier,
            "lora_active": self._backend.active_adapter_count(),
            "lora_path":   self._lora_path,
            "kv":          self.kv_stats(),
            "kv_type":     (self._backend.kv_type() if hasattr(self._backend, "kv_type") else "f16"),
            "vram_mb":     (int(self._backend.vram_mb()) if hasattr(self._backend, "vram_mb") else 0),
            "mtp":         self.mtp_stats(),
            "media":       (self._backend.media_info() if hasattr(self._backend, "media_info") else {}),
            **self._hearing_health(),
        }

    def _hearing_health(self) -> dict:
        """idr0.7.1/.2's hearing settings and routing counts; nothing when
        every hearing flag is off."""
        if not getattr(self, "_audio_stock", False) and not _ears_configured():
            return {}
        stats = getattr(self, "_hearing_stats", None) or {}
        lock = getattr(self, "_hearing_lock", None)
        with (lock or contextlib.nullcontext()):
            routing = {"labels": dict(stats.get("labels", {})), "ears": dict(stats.get("ears", {})),
                       "no_ear": stats.get("no_ear", 0), "mixed": stats.get("mixed", 0),
                       "last": stats.get("last")}
        return {"hearing": {"stock_format": bool(getattr(self, "_audio_stock", False)),
                            "ear_adapter": getattr(self, "_ear_path", "") or None,
                            "ears": dict(getattr(self, "_ear_paths", {}) or {}),
                            "detector": _detect_enabled(),
                            "routing": routing}}

    def mtp_stats(self) -> dict:
        """MTP draft counters ({} on an extension without MTP). Like kv_stats,
        never waits on a running request."""
        if not hasattr(self._backend, "mtp_stats"):
            return {}
        if self._busy() or not self._request_lock.acquire(blocking=False):
            return {**self._mtp_last, "busy": True}
        try:
            self._mtp_last = dict(self._backend.mtp_stats())
            return self._mtp_last
        except Exception as e:  # never fail /health over stats
            logger.debug("mtp_stats failed: %s", e)
            return {"error": str(e)}
        finally:
            self._request_lock.release()

    @contextlib.contextmanager
    def _generation(self):
        """One request at a time on one slot (the request lock); with several
        slots the extension schedules them, and this only counts them so the
        stats readers don't call in while one runs (995m.1)."""
        with self._runaway_guard():
            if getattr(self, "slots", 1) <= 1:
                with self._request_lock:
                    yield
                return
            with self._inflight_lock:
                self._inflight += 1
            try:
                yield
            finally:
                with self._inflight_lock:
                    self._inflight -= 1

    @contextlib.contextmanager
    def _runaway_guard(self):
        """yj81.1: GAIA_CPP_MAX_GENERATION_S > 0 aborts a generation that runs
        longer (off by default). The abort stops every generation in flight,
        so on several slots a runaway takes the others with it."""
        try:
            limit = float(os.environ.get("GAIA_CPP_MAX_GENERATION_S", "0") or 0)
        except ValueError:
            limit = 0.0
        if limit <= 0:
            yield
            return

        def _stop() -> None:
            if self.abort():
                logger.warning("gaia_cpp: a generation ran past %.0f s and was aborted", limit)

        timer = threading.Timer(limit, _stop)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()

    def _busy(self) -> bool:
        return getattr(self, "slots", 1) > 1 and self._inflight > 0

    def generating(self) -> bool:
        """Whether a generation is running now, on any slot. Never waits."""
        native = getattr(getattr(self, "_backend", None), "generating", None)
        if native is not None:
            try:
                return bool(native())
            except Exception:
                pass
        if getattr(self, "slots", 1) <= 1:
            return self._request_lock.locked()
        return self._inflight > 0

    def abort(self, session_id: str = "") -> bool:
        """yj81.1: stop the generations serving `session_id`, or with none
        given every generation in flight. Each ends with what it has (marked
        aborted), queued ones fail, and a reply cut short leaves no KV to
        reuse. False when nothing was stopped or the extension predates it."""
        b = getattr(self, "_backend", None)
        if session_id:
            native = getattr(b, "abort_request", None)
            stopped = bool(native(session_id)) if native is not None else False
        else:
            native = getattr(b, "abort_generation", None)
            stopped = bool(native()) if native is not None else False
        if stopped:
            logger.warning("gaia_cpp: generation aborted%s", f" for {session_id}" if session_id else "")
        return stopped

    # ── KV cache control (d12t) ───────────────────────────────────────────────

    def kv_stats(self) -> dict:
        """Prefix-reuse / snapshot counters, or {} on an older extension.

        Never waits on a running request: the extension's kv_stats takes the
        inference mutex and is called with the GIL held, so during a
        generation it stalled every thread in the process for the whole
        generation — /health with it, and gaia-core's readiness gate turned
        users away ("my inference engine is loading") whenever Core's CPU
        gear was busy. While a request runs, the last reading is served.
        """
        if not self._kv_control:
            return {}
        if self._busy() or not self._request_lock.acquire(blocking=False):
            return {**self._kv_last, "busy": True}
        try:
            self._kv_last = dict(self._backend.kv_stats())
            return self._kv_last
        except Exception as e:  # never fail /health over stats
            logger.debug("kv_stats failed: %s", e)
            return {"error": str(e)}
        finally:
            self._request_lock.release()

    def clear_kv(self) -> bool:
        if not self._kv_control:
            return False
        with self._request_lock:
            self._backend.clear_kv()
        logger.info("gaia_cpp: KV cache and snapshots cleared")
        return True

    def save_kv(self, path: str) -> int:
        """Save the live KV (last prompt + reply) to `path`; tokens saved."""
        if not self._kv_control:
            return 0
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with self._request_lock:
            n = self._backend.save_state(path)
        logger.info("gaia_cpp: KV state saved to %s (%d tokens)", path, n)
        return n

    def load_kv(self, path: str) -> int:
        """Load a saved KV state as the live cache and a pinned baseline."""
        if not self._kv_control or not os.path.exists(path):
            return 0
        with self._request_lock:
            n = self._backend.load_state(path)
        if n:
            logger.info("gaia_cpp: KV state loaded from %s (%d tokens)", path, n)
        else:
            logger.warning("gaia_cpp: KV state %s did not load", path)
        return n

    # ── Continuity (gqqd) ───────────────────────────────────────────────
    # What she was holding survives a release (unload, gear shift, sleep,
    # shutdown): the live KV and the text of the last prompt are saved under
    # GAIA_CPP_CONTINUITY_DIR, keyed by the model file (its resolved path),
    # so a state is only ever loaded back into the model that made it. The
    # text is what /cache/export_context hands the orchestrator's clutch, to
    # replay into the other gear's model (whose KV isn't interchangeable).

    def export_context(self) -> dict:
        """The context to carry across a gear shift, in the shape the torch
        engine's /cache/export_context returns."""
        text, source = self._carried_text()
        tokens = 0
        if self._kv_control:
            try:
                tokens = int(self.kv_stats().get("cached_tokens", 0))
            except Exception:
                tokens = 0
        return {"ok": bool(text), "prefix_text": text, "prefix_tokens": tokens,
                "segments": {}, "segment_count": 0, "source": source}

    def _continuity_base(self) -> Optional[str]:
        if os.environ.get("GAIA_CPP_CONTINUITY", "1") == "0":
            return None
        d = os.environ.get("GAIA_CPP_CONTINUITY_DIR", "/shared/kv_states/continuity")
        model = getattr(self, "model_path", "") or ""
        if not model:
            return None
        real = os.path.realpath(model)
        key = os.path.basename(real).replace(".gguf", "")
        return os.path.join(d, key)

    def _adapter_set(self) -> list:
        """The adapters active now, as [real path, scale], in load order. KV
        computed under one set is wrong under another (h87e bug 7)."""
        return [list(a) for a in getattr(self, "_lora_set", [])]

    @staticmethod
    def _saved_adapter_set(base: str) -> list:
        """The adapters a saved state was computed under; a state saved
        before this was recorded had none (no adapter has run live since)."""
        try:
            with open(base + ".adapters.json", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return []

    def save_continuity(self) -> dict:
        """Save the live KV and the last prompt for this model file."""
        base = self._continuity_base()
        if base is None or not self._kv_control:
            return {"ok": False, "reason": "disabled"}
        self._pending_restore = None
        text, _ = self._carried_text()
        if (text and text != (getattr(self, "_last_prompt", "") or "")
                and not getattr(self, "n_gpu_layers", 0)
                and os.environ.get("GAIA_CPP_CONTINUITY_REREAD_CPU", "0") != "1"):
            # yj81.1: on the CPU the re-read is a full prefill when the live
            # KV holds another request (14.7 s for 1934 tokens, inside a wake
            # that was waiting on it). Keep the text; drop the old state so a
            # mismatched one is never restored. The next load reads the text
            # when it's first used, off the wake.
            for ext in (".kvstate", ".adapters.json"):
                try:
                    os.remove(base + ext)
                except OSError:
                    pass
            os.makedirs(os.path.dirname(base), exist_ok=True)
            with open(base + ".prompt.txt", "w", encoding="utf-8") as f:
                f.write(text)
            logger.info("gaia_cpp: continuity text kept, KV not saved (CPU, live KV is another request; %d chars)",
                        len(text))
            return {"ok": False, "tokens": 0, "path": base, "reason": "text_only"}
        if text:
            # h87e bug 8: the live KV is whichever request ran last, often an
            # internal check after her turn, while the text is her turn's
            # prompt. Read the text back in first (prefix reuse makes it free
            # when it's already there), so the two saved belong together.
            try:
                with self._request_lock:
                    r = _native_call(self._backend.generate, text, 0, 0.0, 1.0, 0, False)
                logger.info("gaia_cpp: continuity text re-read before save (%d tok, %d reused)",
                            r.prompt_tokens, r.reused_tokens)
            except Exception:
                logger.warning("gaia_cpp: could not re-read the continuity text; saving the live KV",
                               exc_info=True)
        n = self.save_kv(base + ".kvstate")
        if n > 0:
            os.makedirs(os.path.dirname(base), exist_ok=True)
            with open(base + ".adapters.json", "w", encoding="utf-8") as f:
                json.dump(self._adapter_set(), f)
        if text:
            os.makedirs(os.path.dirname(base), exist_ok=True)
            with open(base + ".prompt.txt", "w", encoding="utf-8") as f:
                f.write(text)
        return {"ok": n > 0, "tokens": n, "path": base}

    def restore_continuity(self) -> dict:
        """Load this model file's saved KV and last prompt, if there are any."""
        base = self._continuity_base()
        if base is None or not self._kv_control:
            return {"ok": False, "reason": "disabled"}
        try:
            with open(base + ".prompt.txt", encoding="utf-8") as f:
                self._context_prompt = f.read()
        except OSError:
            pass
        if not os.path.exists(base + ".kvstate"):
            return {"ok": False, "tokens": 0, "path": base}
        saved = self._saved_adapter_set(base)
        if saved != self._adapter_set():
            # Computed under other adapters: wrong here. Kept for when the
            # set matches (a standing adapter is loaded after the model).
            self._pending_restore = base
            logger.info("gaia_cpp: continuity KV not restored: saved under adapters %s, active %s",
                        saved, self._adapter_set())
            return {"ok": False, "tokens": 0, "path": base, "reason": "adapters differ"}
        n = self.load_kv(base + ".kvstate")
        return {"ok": n > 0, "tokens": n, "path": base}

    def _restore_if_matching(self) -> None:
        """After an adapter change: a restore skipped for its adapters is
        loaded now if the set matches (the change emptied the cache)."""
        base = getattr(self, "_pending_restore", None)
        if base and self._saved_adapter_set(base) == self._adapter_set():
            self._pending_restore = None
            n = self.load_kv(base + ".kvstate")
            logger.info("gaia_cpp: continuity KV restored after the adapter change (%d tokens)", n)

    def _log_reuse(self, result, prompt: str = "") -> None:
        self._trace(result, prompt)
        if getattr(result, "aborted", False):
            logger.warning("gaia_cpp: generation aborted after %d tokens", result.completion_tokens)
        if self._kv_control and result.prompt_tokens:
            logger.debug("gaia_cpp: prompt %d tok — %d reused%s, %d evaluated%s",
                         result.prompt_tokens, result.reused_tokens,
                         " (snapshot)" if result.snapshot_restored else "",
                         result.evaluated_tokens,
                         f"; MTP {result.draft_accepted}/{result.draft_tokens} drafted accepted"
                         if getattr(result, "draft_tokens", 0) else "")

    # A prompt trace for measuring reuse (yj81): while <trace dir>/ON exists,
    # each request's prompt and its reuse counts go to <trace dir>/<model>.jsonl.
    # The trace dir is GAIA_CPP_TRACE_DIR, else "trace" beside the continuity
    # dir. Off (no ON file) it costs one stat per request.
    _TRACE_MAX_BYTES = 64 * 1024 * 1024

    def _trace_dir(self) -> str:
        d = os.environ.get("GAIA_CPP_TRACE_DIR", "")
        if not d:
            c = os.environ.get("GAIA_CPP_CONTINUITY_DIR", "/shared/kv_states/continuity")
            d = os.path.join(os.path.dirname(c.rstrip("/")), "trace")
        return d

    def _trace(self, result, prompt: str) -> None:
        try:
            d = self._trace_dir()
            if not (prompt and os.path.exists(os.path.join(d, "ON"))):
                return
            model = os.path.basename(os.path.realpath(getattr(self, "model_path", "") or "")).replace(".gguf", "")
            path = os.path.join(d, f"{model or 'model'}.jsonl")
            if os.path.exists(path) and os.path.getsize(path) > self._TRACE_MAX_BYTES:
                return
            rec = {"at": datetime.now(timezone.utc).isoformat(), "prompt_tokens": result.prompt_tokens,
                   "reused": result.reused_tokens, "evaluated": result.evaluated_tokens,
                   "snapshot": bool(getattr(result, "snapshot_restored", False))}
            t0, first, t1 = (getattr(_req_time, k, None) for k in ("t0", "first", "t1"))
            if t0 is not None and t1 is not None:
                rec["elapsed_s"] = round(t1 - t0, 3)
                if first is not None:
                    rec["first_token_s"] = round(first - t0, 3)
                rec["completion_tokens"] = getattr(result, "completion_tokens", None)
            rec["prompt"] = prompt
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            logger.debug("gaia_cpp: prompt trace not written", exc_info=True)

    @staticmethod
    def _call(fn, repetition_penalty: float, *args):
        """Call a generate function with the repetition penalty (frlp) as its
        last argument; an extension built before it takes one argument fewer.
        yj81: the call's start, its first streamed token and its end are kept
        for this thread (_req_time) so the prompt trace can say where the time
        went; a callback argument is wrapped to see the first token."""
        t = _req_time
        t.t0, t.first, t.t1 = time.monotonic(), None, None
        box = [None]   # the native code may call back from its own thread

        def timed(cb):
            def inner(*a, **k):
                if box[0] is None:
                    box[0] = time.monotonic()
                return cb(*a, **k)
            return inner
        args = tuple(timed(a) if callable(a) else a for a in args)
        try:
            if repetition_penalty == 1.0:
                return _native_call(fn, *args)
            try:
                return _native_call(fn, *args, repetition_penalty)
            except TypeError as e:
                if "incompatible function arguments" not in str(e):
                    raise
                return _native_call(fn, *args)
        finally:
            t.first, t.t1 = box[0], time.monotonic()

    # ── A thought with a budget (995m.2) ──────────────────────────────────────

    def _generate_budgeted(self, prompt: str, token_callback, max_tokens: int, temperature: float,
                           top_p: float, repetition_penalty: float, budget: int, close_line: str = ""):
        """Generate with the thought capped at `budget` tokens, as the torch
        path does: the thought runs up to the budget; if it is still open, the
        engine writes the closing line and </think>, and the reply continues
        from there with the rest of max_tokens. The continuation re-reads only
        what it adds: the prompt and the thought are reused from the KV cache
        (d12t). Text is gathered from the stream (reading .text breaks on a
        reply cut inside a multi-byte character: 4xn2).

        Returns (text, prompt_tokens, completion_tokens, last result)."""
        from gaia_engine.thinking import budget_close_text
        pieces: list = []

        def gather(delta: str) -> None:
            pieces.append(delta)
            if token_callback is not None:
                token_callback(delta)

        first = self._call(self._backend.generate_stream, repetition_penalty, prompt, gather,
                           min(budget, max_tokens), temperature, top_p, 0, bool(self.capture_layers))
        self._log_reuse(first, prompt)
        used = first.completion_tokens
        thought = "".join(pieces)
        left = max_tokens - used
        if used < min(budget, max_tokens) or left <= 0:
            return thought, first.prompt_tokens, used, first    # it finished, or no room left
        closing = "" if "</think>" in thought else budget_close_text(close_line)
        if closing:
            gather(closing)
        second = self._call(self._backend.generate_stream, repetition_penalty, prompt + thought + closing,
                            gather, left, temperature, top_p, 0, bool(self.capture_layers))
        self._log_reuse(second, prompt + thought + closing)
        return "".join(pieces), first.prompt_tokens, used + second.completion_tokens, second

    # ── Streaming generation ──────────────────────────────────────────────────

    @_session_tagged
    def stream_to_writer(
        self,
        messages: list,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        session_id: str = "",
        write_fn=None,
        repetition_penalty: float = 1.0,
        enable_thinking: bool = True,
        native_thinking: bool = False,
        thinking_budget: int = 0,
        thinking_close_text: str = "",
    ) -> None:
        """
        Stream SSE directly to write_fn.  No daemon thread, no generator.

        Called from the HTTP handler thread (which has a valid GIL state) so
        pybind11's py::gil_scoped_release works correctly on Python 3.11.

        This is the primary streaming path used by _proxy_stream_cpp().
        Writes activation JSONL after generation completes.
        """
        media: list = []
        prompt = self._build_prompt(messages, enable_thinking=enable_thinking, media=media,
                                    native_thinking=native_thinking)
        gen_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"

        def token_callback(delta: str) -> None:
            if write_fn is None:
                return
            chunk = {
                "id":      gen_id,
                "object":  "chat.completion.chunk",
                "choices": [{"delta": {"content": delta}, "finish_reason": None}],
            }
            write_fn(f"data: {json.dumps(chunk)}\n\n".encode())

        text = None
        ear = self._wants_ear(messages) if media else -1   # idr0.7.2: before the run-alone lock
        with self._generation():
            if media:
                result = self._generate_media(prompt, media, token_callback, max_tokens, temperature,
                                              top_p, repetition_penalty, ear)
            elif thinking_budget > 0 and enable_thinking:
                text, p_tok, c_tok, result = self._generate_budgeted(
                    prompt, token_callback, max_tokens, temperature, top_p, repetition_penalty,
                    thinking_budget, thinking_close_text)
            else:
                result = self._call(self._backend.generate_stream, repetition_penalty,
                                    prompt, token_callback, max_tokens, temperature, top_p,
                                    0,  # top_k
                                    bool(self.capture_layers))
        if text is None:
            self._log_reuse(result, prompt)
            text, p_tok, c_tok = result.text, result.prompt_tokens, result.completion_tokens

        # Write activation log from final result (hidden states of last token)
        if result.hidden_states:
            snapshot = _snapshot_from_hidden_states(result.hidden_states)
            _write_activation(
                tier=self.tier,
                token=result.text[-1] if result.text else "",
                token_idx=result.completion_tokens - 1,
                session_id=session_id,
                snapshot=snapshot,
            )

        # Strip <think> blocks from final output
        final_text = re.sub(r"<think>.*?</think>\s*", "", text.strip(), flags=re.DOTALL)
        if native_thinking and "</think>" in final_text:   # the opening <think> was the prompt's
            final_text = final_text.split("</think>", 1)[1].lstrip()
        if prompt.endswith(_CHANNEL_OPEN):   # 8yyn: her thought channel, opened by the prompt
            final_text = _split_thought_text(_reopen_thought(prompt, final_text))[1].strip()

        # Final SSE chunk with full message + usage
        if write_fn is not None:
            final = {
                "id":      gen_id,
                "object":  "chat.completion.chunk",
                "choices": [{
                    "delta":         {},
                    "finish_reason": _finish_reason(result),
                    "message":       {"role": "assistant", "content": final_text},
                }],
                "usage": {
                    "prompt_tokens":     p_tok,
                    "completion_tokens": c_tok,
                },
            }
            write_fn(f"data: {json.dumps(final)}\n\n".encode())
            write_fn(b"data: [DONE]\n\n")

    def generate_stream_sse(
        self,
        messages: list,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        session_id: str = "",
    ) -> Iterator[bytes]:
        """
        Generator that yields SSE bytes.  Buffers all tokens first then yields.
        Use stream_to_writer() for the HTTP handler path (avoids daemon threads).
        """
        chunks: list = []
        self.stream_to_writer(
            messages, max_tokens, temperature, top_p, session_id,
            write_fn=chunks.append,
        )
        yield from chunks

    @_session_tagged
    def generate_json(
        self,
        messages: list,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        enable_thinking: bool = True,
        repetition_penalty: float = 1.0,
        session_id: str = "",
        native_thinking: bool = False,
        thinking_budget: int = 0,
        thinking_close_text: str = "",
    ) -> dict:
        """Non-streaming generation, returns OpenAI-compatible JSON dict.
        Writes the activation JSONL like stream_to_writer: most of a turn is
        asked for this way, and since Core moved to gaia_cpp (2026-11-10)
        none of it reached the activation stream (the brain map went dark)."""
        media: list = []
        prompt = self._build_prompt(messages, enable_thinking=enable_thinking, media=media,
                                    native_thinking=native_thinking)

        text = None
        ear = self._wants_ear(messages) if media else -1   # idr0.7.2: before the run-alone lock
        with self._generation():
            if media:
                result = self._generate_media(prompt, media, None, max_tokens, temperature,
                                              top_p, repetition_penalty, ear)
            elif thinking_budget > 0 and enable_thinking:
                text, p_tok, c_tok, result = self._generate_budgeted(
                    prompt, None, max_tokens, temperature, top_p, repetition_penalty,
                    thinking_budget, thinking_close_text)
            else:
                result = self._call(self._backend.generate, repetition_penalty,
                                    prompt, max_tokens, temperature, top_p, 0,
                                    bool(self.capture_layers))
        if text is None:
            self._log_reuse(result, prompt)
            text, p_tok, c_tok = result.text, result.prompt_tokens, result.completion_tokens
        text = _reopen_thought(prompt, text)   # the prompt opened it: give the split its marker

        if result.hidden_states:
            try:
                _write_activation(
                    tier=self.tier,
                    token=result.text[-1] if result.text else "",
                    token_idx=result.completion_tokens - 1,
                    session_id=session_id,
                    snapshot=_snapshot_from_hidden_states(result.hidden_states),
                )
            except Exception:
                logger.debug("activation write failed (non-fatal)", exc_info=True)

        # The native thought (Gemma 4 channel or Qwen3 <think>, closed or cut
        # off) travels as reasoning_content; it used to be stripped and lost.
        thought, text = _split_thought_text(text.strip())
        text = text.strip()

        return {
            "id":      f"chatcmpl-{uuid.uuid4().hex[:8]}",
            "object":  "chat.completion",
            "choices": [{
                "index":         0,
                "message":       {"role": "assistant", "content": text,
                                  **({"reasoning_content": thought} if thought is not None else {})},
                "finish_reason": _finish_reason(result),
            }],
            "usage": {
                "prompt_tokens":     p_tok,
                "completion_tokens": c_tok,
                **({"cached_prefix_tokens": result.reused_tokens} if self._kv_control else {}),
            },
        }

    # ── Hidden-state read (d3px) ─────────────────────────────────────────────
    # The mind's own state at the end of a chat-formatted prompt, before it
    # says anything: what a probe reads to tell what a message asks of her.
    # Read-only: nothing is generated and the KV cache is left as it was.

    def read_hidden(self, messages: list, layers: Optional[List[int]] = None,
                    enable_thinking: bool = False) -> dict:
        """{"layers": {layer: [float, ...]}, "prompt_tokens": n} for the last
        prompt token. `layers` defaults to the capture layers set at load."""
        media: list = []
        prompt = self._build_prompt(messages, enable_thinking=enable_thinking, media=media)
        if media:
            raise ValueError("hidden/read takes text messages only")
        want = [int(x) for x in layers] if layers else list(self.capture_layers)
        n_layers = self._backend.n_layer()
        bad = [x for x in want if not 0 <= x < n_layers]
        if bad:
            raise ValueError(f"layers out of range 0..{n_layers - 1}: {bad}")
        if hasattr(self._backend, "read_hidden"):
            # Its own small context on the same weights: no wait for a
            # generation in progress, and the main KV cache is untouched.
            got = self._backend.read_hidden(prompt, want)
            hs = got["layers"]
            missing = [x for x in want if x not in hs]
            if missing:
                raise RuntimeError(f"no hidden state captured for layers {missing}")
            return {"layers": {int(x): np.asarray(hs[x], dtype=np.float32).tolist() for x in want},
                    "prompt_tokens": int(got["prompt_tokens"]), "n_embd": self._backend.n_embd(),
                    "reader": True}
        with self._request_lock:
            changed = sorted(want) != sorted(self.capture_layers)
            if changed:
                self._backend.set_capture_layers(want)
            try:
                result = self._call(self._backend.generate, 1.0, prompt, 0, 0.0, 1.0, 0, True)
            finally:
                if changed:
                    self._backend.set_capture_layers(self.capture_layers)
        hs = result.hidden_states or {}
        missing = [x for x in want if x not in hs]
        if missing:
            raise RuntimeError(f"no hidden state captured for layers {missing}")
        return {"layers": {int(x): np.asarray(hs[x], dtype=np.float32).tolist() for x in want},
                "prompt_tokens": result.prompt_tokens, "n_embd": self._backend.n_embd()}

    # ── Raw completions (ifzh) ───────────────────────────────────────────────
    # /v1/completions: the prompt is used as given (no chat template). The
    # orchestrator's Neural Handoff replays a captured prompt this way with
    # max_tokens=1 to warm the cache: here the prompt lands in the KV prefix
    # cache (and a snapshot when long), so the next turn sharing it skips
    # the read. gaia-core's VLLMRemote create_completion uses it too.

    def complete_json(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7,
                      top_p: float = 0.9, repetition_penalty: float = 1.0) -> dict:
        with self._generation():
            result = self._call(self._backend.generate, repetition_penalty,
                                prompt, max_tokens, temperature, top_p, 0, False)
        self._log_reuse(result, prompt)
        return {
            "id":      f"cmpl-{uuid.uuid4().hex[:8]}",
            "object":  "text_completion",
            "choices": [{"index": 0, "text": result.text, "finish_reason": _finish_reason(result)}],
            "usage": {
                "prompt_tokens":     result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                **({"cached_prefix_tokens": result.reused_tokens} if self._kv_control else {}),
            },
        }

    def complete_to_writer(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7,
                           top_p: float = 0.9, write_fn=None, repetition_penalty: float = 1.0) -> None:
        gen_id = f"cmpl-{uuid.uuid4().hex[:8]}"

        def token_callback(delta: str) -> None:
            if write_fn is not None:
                chunk = {"id": gen_id, "object": "text_completion",
                         "choices": [{"index": 0, "text": delta, "finish_reason": None}]}
                write_fn(f"data: {json.dumps(chunk)}\n\n".encode())

        with self._generation():
            result = self._call(self._backend.generate_stream, repetition_penalty,
                                prompt, token_callback, max_tokens, temperature, top_p, 0, False)
        self._log_reuse(result, prompt)
        if write_fn is not None:
            final = {"id": gen_id, "object": "text_completion",
                     "choices": [{"index": 0, "text": "", "finish_reason": _finish_reason(result)}],
                     "usage": {"prompt_tokens": result.prompt_tokens,
                               "completion_tokens": result.completion_tokens}}
            write_fn(f"data: {json.dumps(final)}\n\n".encode())
            write_fn(b"data: [DONE]\n\n")

    # ── Adapter management ────────────────────────────────────────────────────

    def load_adapter(self, adapter_path: str, scale: float = 1.0) -> bool:
        """Load a GGUF LoRA adapter. Returns True on success."""
        success = self._backend.load_lora(adapter_path, scale)
        if success:
            self._lora_path = adapter_path
            if not hasattr(self, "_lora_set"):
                self._lora_set = []
            self._lora_set.append((os.path.realpath(adapter_path), float(scale)))
            self._restore_if_matching()
            logger.info("Loaded LoRA adapter: %s (scale=%.2f)", adapter_path, scale)
        else:
            logger.warning("Failed to load LoRA adapter: %s", adapter_path)
        return success

    def unload_adapter(self) -> None:
        """Unload all LoRA adapters."""
        self._backend.clear_lora()
        self._lora_path = None
        self._lora_set = []
        self._restore_if_matching()
        logger.info("LoRA adapters cleared")

    # ── The ear (idr0.7.1): an adapter for audio requests only ────────────────
    #
    # The extension parses the adapter once at start (load_lora_standby) and
    # keeps it detached. generate_media(..., lora_extra=id) attaches it next to
    # whatever adapter set is active, for that request only, and puts the set
    # back before it returns: llama.cpp applies LoRA per graph, so switching is
    # a pointer swap and a graph rebuild, not a reload. It is all done under
    # the extension's run-alone lock, which the slot scheduler also waits on,
    # so no other request (one slot or several) ever runs with the ear on.
    # The KV cache can't mix the two states either: a media request reads its
    # prompt into an emptied cache, takes no snapshot and leaves the cache
    # empty, and the run-alone lock drops the slots' cached prompts; only text
    # prompts are ever cached, and those always run without the ear.

    def _load_ear(self, spec: str, label: str = "speech") -> None:
        """Parse the adapter for `label` once and keep it detached. Two labels
        naming the same file share one loaded copy."""
        path = _resolve_adapter_file(spec)
        if not path:
            logger.warning("gaia_cpp: %s ear %r: no adapter.gguf found; hearing %s without an ear",
                           label, spec, label)
            return
        if not hasattr(self._backend, "load_lora_standby"):
            logger.warning("gaia_cpp: %s ear set, but this extension predates per-request "
                           "adapters (rebuild gaia_cpp); hearing without an ear", label)
            return
        if not hasattr(self, "_ears"):
            self._ears, self._ear_paths = {}, {}
        same = [lab for lab, p in self._ear_paths.items() if p == path]
        ear = self._ears[same[0]] if same else int(self._backend.load_lora_standby(path))
        if ear < 0:
            logger.warning("gaia_cpp: could not load the %s ear %s; hearing without it", label, path)
            return
        self._ears[label], self._ear_paths[label] = ear, path
        if label == "speech":
            self._ear_id, self._ear_path = ear, path
        logger.info("gaia_cpp: %s ear %s, on for audio heard as %s only", label, path, label)

    def _ear_map(self) -> dict:
        ears = getattr(self, "_ears", None)
        if ears:
            return ears
        sid = getattr(self, "_ear_id", -1)   # an adapter built before idr0.7.2's map
        return {"speech": sid} if sid >= 0 else {}

    def _wants_ear(self, messages) -> int:
        """The ear adapter id for this request, or -1. With no ear configured
        (or no audio) nothing is decoded or classified. Otherwise each clip is
        classified and the ear mapped to the request's kind of sound is
        chosen (none for kinds without one, or a mix). GAIA_AUDIO_DETECT=0:
        the speech ear on every audio request (f06d381's behaviour)."""
        ears = self._ear_map()
        if not ears or not _has_audio(messages):
            return -1
        if not _detect_enabled():
            return ears.get("speech", -1)
        dets = []
        for clip in _audio_clips(messages):
            d = _classify_clip(clip)
            if d.duration_s > 0 or d.label == "silence":
                dets.append(d)
        label, reason = _route_label(dets)
        ear = ears.get(label, -1)
        chosen = label if ear >= 0 else None
        conf = dets[0].confidence if len(dets) == 1 else None
        frac = dets[0].speech_fraction if len(dets) == 1 else None
        ms = round(sum(d.ms for d in dets), 1)
        logger.info("gaia_cpp hearing: %s (%s; confidence %s, speech fraction %s, %.1f ms) -> %s",
                    label, reason, conf, frac, ms, f"{chosen} ear" if chosen else "no ear")
        self._count_hearing(label, chosen, {"label": label, "reason": reason, "confidence": conf,
                                            "speech_fraction": frac, "ear": chosen, "ms": ms,
                                            "clips": [d.to_dict() for d in dets]})
        return ear

    def _count_hearing(self, label: str, ear, last: dict) -> None:
        if not hasattr(self, "_hearing_lock"):
            self._hearing_lock = threading.Lock()
        with self._hearing_lock:
            st = getattr(self, "_hearing_stats", None)
            if st is None:
                st = self._hearing_stats = {"labels": {}, "ears": {}, "no_ear": 0, "mixed": 0, "last": None}
            if label == "mixed":
                st["mixed"] += 1
            else:
                st["labels"][label] = st["labels"].get(label, 0) + 1
            if ear:
                st["ears"][ear] = st["ears"].get(ear, 0) + 1
            else:
                st["no_ear"] += 1
            st["last"] = last

    def _generate_media(self, prompt: str, media: list, token_callback, max_tokens: int,
                        temperature: float, top_p: float, repetition_penalty: float, ear=-1):
        """generate_media, with ear adapter `ear` (an id from load_lora_standby)
        on for this request; -1 / None / False: no ear."""
        args = (prompt, media, token_callback, max_tokens, temperature, top_p, 0,
                bool(self.capture_layers))
        if ear is True:            # pre-idr0.7.2 callers passed a bool for the speech ear
            ear = getattr(self, "_ear_id", -1)
        if ear is None or ear is False or int(ear) < 0:
            return self._call(self._backend.generate_media, repetition_penalty, *args)
        return _native_call(self._backend.generate_media, *args, repetition_penalty,
                            lora_extra=int(ear), lora_extra_scale=1.0)

    # ── Prompt formatting ─────────────────────────────────────────────────────

    def _template_thinks(self) -> bool:
        """Whether the GGUF's own chat template knows think blocks (see
        prompt_format.template_thinks); read once from its header."""
        thinks = getattr(self, "_thinks_cache", None)
        if thinks is None:
            from gaia_engine.prompt_format import gguf_string, template_thinks
            path = os.path.realpath(self.model_path or "")
            thinks = template_thinks(gguf_string(path, "tokenizer.chat_template") if path else None)
            self._thinks_cache = thinks
            if not thinks:
                logger.info("gaia_cpp: the model's template has no think blocks; none written")
        return thinks

    def _family(self) -> str:
        """'gemma' or 'chatml', from the GGUF's general.architecture.

        This used to test the path for 'gemma' — via an attribute nothing ever
        set, so every model, Gemma included, was prompted in ChatML. The
        resolved file name is only a fallback for an extension built before
        architecture() existed (core.gguf is a symlink that says nothing).
        """
        family = getattr(self, "_family_cache", None)
        if family is None:
            arch = ""
            try:
                arch = (self._backend.architecture() or "").lower()
            except AttributeError:
                pass
            name = arch or os.path.basename(os.path.realpath(self.model_path or "")).lower()
            family = "gemma" if name.startswith("gemma") or "gemma" in name else "chatml"
            self._family_cache = family
            logger.info("gaia_cpp prompt format: %s (architecture=%r)", family, arch or None)
        return family


    def _escaper(self):
        """The content escaper for this model's vocabulary (prompt_format.
        ContentEscaper), read once from the GGUF; the family's known tokens
        when the file can't be read."""
        esc = getattr(self, "_escaper_cache", None)
        if esc is None:
            from gaia_engine.prompt_format import ContentEscaper, gguf_special_tokens
            marker = getattr(self, "_media_marker", "") or "<__media__>"
            path = os.path.realpath(self.model_path or "") if getattr(self, "model_path", None) else ""
            vocab = gguf_special_tokens(path) if path and os.path.isfile(path) else None
            if vocab:
                esc = ContentEscaper(vocab[0], vocab[1], marker)
            else:
                try:
                    family = self._family()
                except Exception:
                    family = "chatml"
                esc = ContentEscaper.for_family(family, marker)
            self._escaper_cache = esc
        return esc

    def _content(self, content, media: Optional[list], role: str = "user") -> str:
        """A message's content as prompt text. A list of OpenAI-style parts
        (frlp) gives its text parts in order; each image or audio part becomes
        the projector's media marker, with the file's bytes appended to
        `media`, when a projector is loaded and `media` is given. Otherwise
        media parts are left out (they used to reach the prompt as a Python
        list repr). Text is escaped for `role` (`_escaper`), so it stays text
        when tokenized; the markers added here are not."""
        esc = self._escaper()
        if not isinstance(content, list):
            return esc.escape("" if content is None else str(content), role)
        marker = getattr(self, "_media_marker", "") if media is not None else ""
        out = []
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "")
            if ptype == "text":
                out.append(esc.escape(part.get("text", ""), role))
                continue
            data = None
            try:
                data = _media_bytes(part)
            except Exception as e:  # undecodable media: say so in place
                logger.warning("gaia_cpp: media part not decoded: %s", e)
            if data is None:
                continue
            if marker:
                media.append(data)
                out.append(marker)
            else:
                logger.warning("gaia_cpp: %s part dropped (no projector loaded)", ptype)
        return "".join(out)

    def _build_prompt(self, messages: list, enable_thinking: bool = True,
                      media: Optional[list] = None, native_thinking: bool = False) -> str:
        """Render the prompt and remember it, when it is text only, as the
        context the clutch exports (gqqd)."""
        prompt = self._render_prompt(messages, enable_thinking=enable_thinking, media=media,
                                     **({"native_thinking": True} if native_thinking else {}))
        if not media:
            self._last_prompt = prompt
            if getattr(getattr(self, "_ctx_local", None), "continuity", False):
                self._context_prompt = prompt
        return prompt

    def continuity_request(self, on: bool) -> None:
        """Mark the requests on this thread as the conversation's own turn
        (the client sends "continuity": true); their prompt is the context
        carried across a gear shift, rather than whichever internal check
        ran last."""
        if not hasattr(self, "_ctx_local"):
            self._ctx_local = threading.local()
        self._ctx_local.continuity = bool(on)

    def _carried_text(self) -> Tuple[str, str]:
        ctx = getattr(self, "_context_prompt", "") or ""
        if ctx:
            return ctx, "gaia_cpp:conversation"
        return getattr(self, "_last_prompt", "") or "", "gaia_cpp:last_prompt"

    def _render_prompt(self, messages: list, enable_thinking: bool = True,
                       media: Optional[list] = None, native_thinking: bool = False) -> str:
        """Build formatted prompt for the model family.

        Currently supports ChatML (Qwen) and Gemma 4 turn format.
        The cpp/GGUF backend detects model family from the model path.

        When enable_thinking=False, injects an empty think block after the
        assistant start token to suppress chain-of-thought mode.

        `media` (frlp): pass a list to collect image/audio bytes for
        generate_media(); the prompt then carries a marker for each.
        """
        is_gemma = self._family() == "gemma"
        if media is not None and _has_audio(messages):
            messages = _with_hearing_note(messages)   # idr0.7.3
        # idr0.7.1: a request with audio, in Gemma 4's own format, audio after
        # the text. Thinking only when asked for natively: in this format
        # thinking is on with <|think|> in the system turn, whereas the house
        # format's "thinking on" only leaves the empty block out.
        if is_gemma and getattr(self, "_audio_stock", False) and _has_audio(messages):
            from gaia_engine.prompt_format import stock_gemma4
            messages = [{**m, "role": safe_role(m.get("role", "user")),
                         "content": self._content(m.get("content", ""), media, m.get("role", "user"))}
                        for m in _audio_last(messages)]
            return stock_gemma4(messages, enable_thinking=bool(enable_thinking and native_thinking))

        messages = [{**m, "role": safe_role(m.get("role", "user")),
                     "content": self._content(m.get("content", ""), media, m.get("role", "user"))}
                    for m in messages]

        if is_gemma and getattr(self, "prompt_format", "house") == "stock":
            from gaia_engine.prompt_format import stock_gemma4
            return stock_gemma4(messages, enable_thinking=enable_thinking)

        if is_gemma:
            parts = []
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                parts.append(f"<|turn>{role}<turn|>\n{content}")
            if enable_thinking and native_thinking:
                # 8yyn: open her thought channel, as ChatML opens <think>. The
                # 12B Core has no thinking adapter and never opened it herself:
                # her answer came back as an unclosed "thought" and was asked
                # for again. Opened, she thinks, closes it and answers (3/3).
                parts.append("<|turn>assistant<turn|>\n" + _CHANNEL_OPEN)
            elif enable_thinking:
                parts.append("<|turn>assistant<turn|>\n")
            else:
                parts.append("<|turn>assistant<turn|>\n<|think|>\n\n<|think|>\n\n")
            return "\n".join(parts)

        # ChatML (Qwen/default)
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        if enable_thinking and native_thinking:
            # As the torch path's ChatFormatter: the engine opens the thought
            # (prime_thinking_v1+ learned to write <think> itself, and when
            # sampling skipped that token it never thought).
            parts.append("<|im_start|>assistant\n<think>\n")
        elif enable_thinking or not self._template_thinks():
            parts.append("<|im_start|>assistant\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "\n".join(parts)
