"""idr0.7.1: hearing on gaia_cpp. GAIA_AUDIO_STOCK_FORMAT renders a request
that carries audio in Gemma 4's own format with the audio after the text;
GAIA_AUDIO_ADAPTER is an "ear" LoRA on for audio requests only. Both off by
default, and then every prompt is byte for byte what it was."""

import base64
import os
import re
import threading
import types

import pytest

backend = pytest.importorskip("gaia_engine.cpp.backend")

WAV = b"RIFF....WAVEfake"
PNG = b"\x89PNG\r\n\x1a\nfake"
ASR = "Transcribe the following speech segment in English into English text."


def _adapter(marker="<M>", stock=False, ear=-1):
    a = object.__new__(backend.GaiaCppBackendAdapter)
    a._media_marker = marker
    a.prompt_format = "house"
    a._family = lambda: "gemma"
    a._audio_stock = stock
    a._ear_id = ear
    a._ear_path = "/models/lora_adapters/ear/adapter.gguf" if ear >= 0 else ""
    return a


def _audio():
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(WAV).decode(), "format": "wav"}}


def _image():
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()}}


AUDIO_MSGS = [{"role": "system", "content": "You are GAIA. "},
              {"role": "user", "content": [_audio(), {"type": "text", "text": " " + ASR + "\n"}]}]
TEXT_MSGS = [{"role": "system", "content": "You are GAIA."}, {"role": "user", "content": "Hi there"}]


# ── flags off: today's prompts exactly ───────────────────────────────────────

def test_flags_default_off(monkeypatch):
    monkeypatch.delenv("GAIA_AUDIO_STOCK_FORMAT", raising=False)
    assert backend._audio_stock_enabled() is False
    monkeypatch.setenv("GAIA_AUDIO_STOCK_FORMAT", "1")
    assert backend._audio_stock_enabled() is True


def test_flag_off_audio_prompt_is_the_house_prompt_byte_for_byte():
    for thinking in (True, False):
        media = []
        p = _adapter(stock=False)._build_prompt(AUDIO_MSGS, enable_thinking=thinking, media=media)
        tail = "\n<|turn>assistant<turn|>\n" + ("" if thinking else "<|think|>\n\n<|think|>\n\n")
        assert p == f"<|turn>system<turn|>\nYou are GAIA. \n<|turn>user<turn|>\n<M> {ASR}\n{tail}"
        assert media == [WAV]


def test_flag_off_and_on_text_prompts_identical():
    for msgs in (TEXT_MSGS, [{"role": "user", "content": [_image(), {"type": "text", "text": "What?"}]}]):
        for thinking in (True, False):
            off, on = [], []
            a = _adapter(stock=False)._build_prompt(msgs, enable_thinking=thinking, media=off)
            b = _adapter(stock=True)._build_prompt(msgs, enable_thinking=thinking, media=on)
            assert a == b and off == on


# ── flag on: audio requests in the stock format, audio last ──────────────────

def test_flag_on_audio_rendered_stock_with_audio_after_text():
    media = []
    p = _adapter(stock=True)._build_prompt(AUDIO_MSGS, enable_thinking=False, media=media)
    # As gemma-4-12B-it's own template renders it (text trimmed, then the clip),
    # the condition the hearing test measured at 25% WER instead of 43-48%.
    assert p == (f"<|turn>system\nYou are GAIA.<turn|>\n<|turn>user\n{ASR}<M><turn|>\n"
                 "<|turn>model\n<|channel>thought\n<channel|>")
    assert media == [WAV]


def test_flag_on_no_thinking_unless_asked_natively():
    a = _adapter(stock=True)
    # "thinking on" in the house sense (the default) must not switch Gemma 4's
    # thinking on: no <|think|> in the system turn.
    for p in (a._build_prompt(AUDIO_MSGS, enable_thinking=True, media=[]),
              a._build_prompt(AUDIO_MSGS, enable_thinking=False, media=[])):
        assert "<|think|>" not in p and p.endswith("<|turn>model\n<|channel>thought\n<channel|>")
    asked = a._build_prompt(AUDIO_MSGS, enable_thinking=True, media=[], native_thinking=True)
    assert asked.startswith("<|turn>system\n<|think|>\nYou are GAIA.") and asked.endswith("<|turn>model\n")


def test_audio_moves_after_text_and_images_keep_their_place():
    msgs = [{"role": "user", "content": [
        _audio(), {"type": "text", "text": "First"}, _image(), {"type": "text", "text": " then"}]}]
    media = []
    p = _adapter(stock=True)._build_prompt(msgs, enable_thinking=False, media=media)
    assert "<|turn>user\nFirst<M>then<M><turn|>" in p
    assert media == [PNG, WAV]   # bytes follow their markers


def test_stock_audio_only_for_gemma():
    a = _adapter(stock=True)
    a._family = lambda: "chatml"
    a._template_thinks = lambda: True
    p = a._build_prompt(AUDIO_MSGS, enable_thinking=False, media=[])
    assert p.startswith("<|im_start|>system\nYou are GAIA. <|im_end|>") and "<M> " + ASR in p


# ── the ear: on for audio requests only ──────────────────────────────────────

def _result(text="ok"):
    return types.SimpleNamespace(text=text, prompt_tokens=10, completion_tokens=1, reused_tokens=0,
                                 evaluated_tokens=10, snapshot_restored=False, draft_tokens=0,
                                 draft_accepted=0, hidden_states={})


class Ext:
    """Records which generate call each request made and with what adapter."""

    def __init__(self):
        self.calls = []

    def generate_media(self, *args, **kw):
        self.calls.append(("media", kw.get("lora_extra", -1), args[1]))
        return _result()

    def generate(self, *args, **kw):
        self.calls.append(("generate", kw.get("lora_extra", -1), None))
        return _result()

    def generate_stream(self, prompt, cb, *args, **kw):
        self.calls.append(("stream", kw.get("lora_extra", -1), None))
        return _result()


def _wired(ear):
    a = _adapter(stock=True, ear=ear)
    a._backend = Ext()
    a._request_lock = threading.Lock()
    a._kv_control = False
    a.capture_layers = []
    return a


def test_ear_only_on_audio_requests(monkeypatch):
    monkeypatch.setenv("GAIA_AUDIO_DETECT", "0")   # f06d381's behaviour: no detector
    a = _wired(ear=0)
    image = [{"role": "user", "content": [{"type": "text", "text": "What?"}, _image()]}]
    a.generate_json(AUDIO_MSGS, max_tokens=4, temperature=0.0)
    a.generate_json(TEXT_MSGS, max_tokens=4, temperature=0.0)
    a.generate_json(image, max_tokens=4, temperature=0.0)
    a.stream_to_writer(AUDIO_MSGS, max_tokens=4, write_fn=lambda b: None)
    a.stream_to_writer(TEXT_MSGS, max_tokens=4, write_fn=lambda b: None)
    assert a._backend.calls == [("media", 0, [WAV]), ("generate", -1, None), ("media", -1, [PNG]),
                                ("media", 0, [WAV]), ("stream", -1, None)]


def test_no_ear_configured_calls_are_as_before():
    a = _wired(ear=-1)
    a.generate_json(AUDIO_MSGS, max_tokens=4, temperature=0.0, repetition_penalty=1.1)
    kind, lora, media = a._backend.calls[0]
    assert kind == "media" and lora == -1 and media == [WAV]


def test_ear_without_projector_is_a_text_request_without_the_ear():
    a = _wired(ear=0)
    a._media_marker = ""
    a.generate_json(AUDIO_MSGS, max_tokens=4, temperature=0.0)
    assert a._backend.calls == [("generate", -1, None)]


def test_load_ear_needs_the_newer_extension(tmp_path, monkeypatch):
    d = tmp_path / "ear_v1"
    d.mkdir()
    (d / "adapter.gguf").write_bytes(b"GGUF")
    monkeypatch.setenv("GAIA_AUDIO_ADAPTER_ROOT", str(tmp_path))
    assert backend._resolve_adapter_file("ear_v1") == str(d / "adapter.gguf")
    assert backend._resolve_adapter_file(str(d)) == str(d / "adapter.gguf")
    assert backend._resolve_adapter_file("missing") == ""

    old = _adapter()
    old._backend = types.SimpleNamespace()          # extension without standby adapters
    old._load_ear("ear_v1")
    assert old._ear_id == -1

    loaded = []
    new = _adapter()
    new._backend = types.SimpleNamespace(load_lora_standby=lambda p: loaded.append(p) or 0)
    new._load_ear("ear_v1")
    assert new._ear_id == 0 and loaded == [str(d / "adapter.gguf")]
    monkeypatch.delenv("GAIA_AUDIO_EARS", raising=False)
    monkeypatch.delenv("GAIA_AUDIO_ADAPTER", raising=False)
    assert new._hearing_health() == {}  # no env set: health unchanged
    monkeypatch.setenv("GAIA_AUDIO_ADAPTER", "ear_v1")
    assert new._hearing_health()["hearing"]["ear_adapter"] == str(d / "adapter.gguf")


# ── the KV cache never carries the ear's state ───────────────────────────────
# The extension's guarantee, checked in its source (it can't run here): the
# ear is attached only inside generate_media, which reads into an emptied
# cache, takes no snapshot, leaves the cache empty, and puts the adapter set
# back before the run-alone lock is released; text requests never take it.

def _cpp_source():
    path = os.path.join(os.path.dirname(backend.__file__), "gaia_cpp.cpp")
    with open(path) as f:
        return f.read()


def test_ear_kv_never_shared_with_text_requests():
    src = _cpp_source()
    m = re.search(r"GenerateResult generate_media\((.*?)\n    // ── KV cache control", src, re.S)
    assert m, "generate_media not found"
    body = m.group(1)
    assert "_take_snapshot" not in body and "_try_restore" not in body
    assert body.count("llama_memory_clear(llama_get_memory(ctx_), true)") >= 2
    lock_at = body.index("ExclusiveLock lock(this)")
    restore_at = body.index("} lora_restore;")
    attach_at = body.index("standby_lora_[")
    clear_at = body.index("llama_memory_clear")
    assert lock_at < restore_at < attach_at < clear_at   # restored before the lock goes
    # The ear is attached nowhere else.
    assert src.count("standby_lora_[") == 1


# ── idr0.7.2: ears by kind of sound ──────────────────────────────────────────

import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import _synth_audio as sa  # noqa: E402


def _clip_msgs(*clips):
    parts = [{"type": "input_audio", "input_audio": {"data": base64.b64encode(c).decode(), "format": "wav"}}
             for c in clips]
    return [{"role": "user", "content": parts + [{"type": "text", "text": "What do you hear?"}]}]


SPEECH = sa.wav_bytes(sa.speechlike(seed=2))
TONE = sa.wav_bytes(sa.tone())
NOISE = sa.wav_bytes(sa.noise())
MELODY = sa.wav_bytes(sa.melody())
QUIET = sa.wav_bytes(sa.silence())


def _routed(ears):
    a = _wired(ear=ears.get("speech", -1))
    a._ears = dict(ears)
    a._ear_paths = {k: f"/models/lora_adapters/{k}_ear/adapter.gguf" for k in ears}
    return a


def test_parse_ears_map_and_alias():
    assert backend._parse_ears("speech=ear_v1, music=/m/music_ear ") == {"speech": "ear_v1", "music": "/m/music_ear"}
    assert backend._parse_ears("", "ear_v1") == {"speech": "ear_v1"}               # alias
    assert backend._parse_ears("music=m", "ear_v1") == {"music": "m", "speech": "ear_v1"}
    assert backend._parse_ears("speech=a", "b") == {"speech": "a"}                 # explicit wins
    assert backend._parse_ears("voice=x,speech=,=y,junk", "") == {}                # all ignored
    assert backend._parse_ears("", "") == {}


def test_route_label_majority_or_mixed():
    D = lambda lab, s: types.SimpleNamespace(label=lab, duration_s=s)  # noqa: E731
    assert backend._route_label([]) == ("other", "no decodable audio")
    assert backend._route_label([D("music", 3)])[0] == "music"
    assert backend._route_label([D("speech", 8), D("other", 2)])[0] == "speech"
    lab, why = backend._route_label([D("speech", 5), D("other", 5)])
    assert lab == "mixed" and "speech 50%" in why


def test_speech_ear_only_for_speech():
    a = _routed({"speech": 0})
    assert a._wants_ear(_clip_msgs(SPEECH)) == 0
    for clip in (TONE, NOISE, MELODY, QUIET, b"RIFF....WAVEfake"):
        assert a._wants_ear(_clip_msgs(clip)) == -1
    assert a._wants_ear(TEXT_MSGS) == -1


def test_each_label_gets_its_own_ear_and_unmapped_get_none():
    a = _routed({"speech": 0, "music": 1})
    assert a._wants_ear(_clip_msgs(MELODY)) == 1
    assert a._wants_ear(_clip_msgs(SPEECH)) == 0
    assert a._wants_ear(_clip_msgs(NOISE)) == -1
    a = _routed({"music": 1})              # no speech ear: speech hears without one
    assert a._wants_ear(_clip_msgs(SPEECH)) == -1


def test_several_clips_majority_by_duration_or_none():
    a = _routed({"speech": 0})
    long_speech = sa.wav_bytes(sa.speechlike(d=9, seed=5))
    short_tone = sa.wav_bytes(sa.tone(d=1.5))
    assert a._wants_ear(_clip_msgs(long_speech, short_tone)) == 0
    assert a._wants_ear(_clip_msgs(SPEECH, NOISE)) == -1           # 6 s vs 5 s: mixed
    assert a._hearing_stats["mixed"] == 1


def test_generate_attaches_the_routed_ear():
    a = _routed({"speech": 0, "music": 3})
    a.generate_json(_clip_msgs(SPEECH), max_tokens=4, temperature=0.0)
    a.generate_json(_clip_msgs(MELODY), max_tokens=4, temperature=0.0)
    a.generate_json(_clip_msgs(TONE), max_tokens=4, temperature=0.0)
    a.stream_to_writer(_clip_msgs(SPEECH), max_tokens=4, write_fn=lambda b: None)
    assert [c[:2] for c in a._backend.calls] == [("media", 0), ("media", 3), ("media", -1), ("media", 0)]


def test_detector_off_puts_the_speech_ear_on_every_clip(monkeypatch):
    monkeypatch.setenv("GAIA_AUDIO_DETECT", "0")
    a = _routed({"speech": 0, "music": 1})
    assert a._wants_ear(_clip_msgs(TONE)) == 0


def test_no_ear_configured_never_runs_the_detector(monkeypatch):
    from gaia_engine import audio_detect

    def boom(*a, **k):
        raise AssertionError("detector ran with no ear configured")
    monkeypatch.setattr(audio_detect, "classify_audio", boom)
    monkeypatch.delenv("GAIA_AUDIO_EARS", raising=False)
    monkeypatch.delenv("GAIA_AUDIO_ADAPTER", raising=False)
    a = _wired(ear=-1)
    a._audio_stock = False
    a.generate_json(_clip_msgs(SPEECH), max_tokens=4, temperature=0.0, repetition_penalty=1.1)
    assert a._backend.calls[0][:2] == ("media", -1)
    assert a._hearing_health() == {}


def test_health_counts_labels_and_ears(monkeypatch):
    monkeypatch.setenv("GAIA_AUDIO_EARS", "speech=speech_ear")
    a = _routed({"speech": 0})
    for clip in (SPEECH, SPEECH, TONE, QUIET):
        a._wants_ear(_clip_msgs(clip))
    h = a._hearing_health()["hearing"]
    assert h["ears"] == {"speech": "/models/lora_adapters/speech_ear/adapter.gguf"}
    assert h["detector"] is True
    r = h["routing"]
    assert r["labels"] == {"speech": 2, "other": 1, "silence": 1}
    assert r["ears"] == {"speech": 2} and r["no_ear"] == 2
    assert r["last"]["label"] == "silence" and r["last"]["ear"] is None


def test_two_labels_one_file_share_one_load(tmp_path):
    d = tmp_path / "ear"
    d.mkdir()
    (d / "adapter.gguf").write_bytes(b"GGUF")
    loaded = []
    a = _adapter()
    a._backend = types.SimpleNamespace(load_lora_standby=lambda p: loaded.append(p) or 7)
    a._load_ear(str(d), "speech")
    a._load_ear(str(d), "music")
    assert loaded == [str(d / "adapter.gguf")] and a._ears == {"speech": 7, "music": 7}
    assert a._ear_id == 7


# ── idr0.7.3: the detector's reading as a fact next to the clip ──────────────

def _note_in(prompt):
    return backend._HEARING_NOTE in prompt


@pytest.mark.parametrize("clip", [TONE, NOISE, MELODY])
def test_sound_that_isnt_speech_gets_the_reading(clip, monkeypatch):
    monkeypatch.setenv("GAIA_AUDIO_NOTE", "1")
    media = []
    p = _adapter(stock=True)._build_prompt(_clip_msgs(clip), enable_thinking=False, media=media)
    assert _note_in(p) and p.index(backend._HEARING_NOTE) < p.index("<M>")
    assert media == [clip]                       # the clip itself is unchanged


@pytest.mark.parametrize("clip", [SPEECH, QUIET, b"RIFF....WAVEfake"])
def test_speech_silence_and_undecodable_clips_get_none(clip, monkeypatch):
    monkeypatch.setenv("GAIA_AUDIO_NOTE", "1")
    assert not _note_in(_adapter(stock=True)._build_prompt(_clip_msgs(clip), enable_thinking=False, media=[]))


def test_the_note_is_a_switch_away(monkeypatch):
    monkeypatch.setenv("GAIA_AUDIO_NOTE", "0")
    assert not _note_in(_adapter(stock=True)._build_prompt(_clip_msgs(NOISE), enable_thinking=False, media=[]))


def test_text_prompts_never_classify(monkeypatch):
    monkeypatch.setattr(backend, "_classify_clip", lambda d: (_ for _ in ()).throw(AssertionError("classified")))
    _adapter(stock=True)._build_prompt(TEXT_MSGS, enable_thinking=False, media=[])


def test_a_clip_is_classified_once_per_request(monkeypatch):
    backend._DETECT_CACHE.clear()
    from gaia_engine import audio_detect
    calls = []
    real = audio_detect.classify_audio
    monkeypatch.setattr(audio_detect, "classify_audio", lambda d, **k: calls.append(1) or real(d, **k))
    a = _routed({"speech": 0})
    msgs = _clip_msgs(NOISE)
    a._build_prompt(msgs, enable_thinking=False, media=[])
    a._wants_ear(msgs)
    assert len(calls) == 1


def test_the_note_is_off_by_default(monkeypatch):
    monkeypatch.delenv("GAIA_AUDIO_NOTE", raising=False)
    assert not _note_in(_adapter(stock=True)._build_prompt(_clip_msgs(NOISE), enable_thinking=False, media=[]))
