"""idr0.7.2: the audio detector that picks an ear (speech / music / other /
silence). Synthetic sounds only; the real-clip measurements are in
scripts/calibrate_audio_detect.py."""

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import _synth_audio as sa  # noqa: E402

ad = pytest.importorskip("gaia_engine.audio_detect")
pytest.importorskip("scipy")


def _label(x):
    return ad.classify_samples(x).label


def test_silence():
    d = ad.classify_samples(sa.silence())
    assert d.label == "silence" and d.confidence == 1.0 and d.speech_fraction == 0.0
    assert _label(sa.noise(a=1e-4)) == "silence"          # -80 dBFS hiss
    assert _label(np.zeros(100, np.float32)) == "silence"  # shorter than a frame


def test_tone_and_noise_are_other():
    for f in (200.0, 440.0, 1000.0, 3000.0):
        assert _label(sa.tone(f)) == "other", f
    assert _label(sa.noise()) == "other"


def test_pulsed_tone_has_rhythm_but_no_voice():
    d = ad.classify_samples(sa.am_tone())
    assert d.label != "speech" and d.speech_prob <= 0.05


def test_am_modulated_speech_like_signal_is_speech():
    for seed in range(5):
        d = ad.classify_samples(sa.speechlike(seed=seed))
        assert d.label == "speech", seed
        assert d.confidence > 0.9 and d.speech_fraction >= 0.75


def test_melody_is_music_not_speech():
    for seed in range(5):
        assert _label(sa.melody(seed=seed)) == "music", seed


def test_speech_fraction_counts_windows():
    x = np.concatenate([sa.speechlike(d=4, seed=3), sa.silence(4)])
    d = ad.classify_samples(x)
    assert 0.25 <= d.speech_fraction <= 0.75


def test_decode_wav_resamples_and_mixes_down():
    x = sa.speechlike(seed=1)
    for sr, ch in ((16000, 1), (44100, 2), (8000, 1)):
        xs = np.interp(np.arange(0, x.size, 16000 / sr), np.arange(x.size), x).astype(np.float32)
        y = ad.decode_audio(sa.wav_bytes(xs, sr, ch))
        assert abs(y.size - x.size) <= 16000 * 0.01
        assert ad.classify_audio(sa.wav_bytes(xs, sr, ch)).label == "speech"


def test_stdlib_wav_reader_matches(monkeypatch):
    data = sa.wav_bytes(sa.tone(), 22050, 2)
    x, sr = ad._decode_wav_pcm(data)
    assert sr == 22050 and x.ndim == 1 and abs(float(np.max(np.abs(x))) - 0.3) < 0.01
    # Without soundfile the stdlib reader decodes WAV on its own.
    monkeypatch.setitem(sys.modules, "soundfile", None)
    assert ad.decode_audio(data).size == pytest.approx(5 * 16000 * 16000 / 22050, abs=5)  # 80000 samples at 22.05 kHz


def test_undecodable_is_other_with_no_confidence():
    for junk in (b"", b"RIFF....WAVEfake", b"\x89PNG\r\n\x1a\nnot audio"):
        d = ad.classify_audio(junk)
        assert d.label == "other" and d.confidence == 0.0 and d.duration_s == 0.0


def test_fast_enough():
    data = sa.wav_bytes(np.concatenate([sa.speechlike(d=5, seed=4), sa.noise(5)]))
    ad.classify_audio(data)
    t = time.perf_counter()
    for _ in range(5):
        ad.classify_audio(data)
    ms = (time.perf_counter() - t) * 1000 / 5
    assert ms < 250, ms    # ~20 ms on one core; generous for loaded CI hosts


def test_detection_dict_and_weights_shape():
    d = ad.classify_samples(sa.tone()).to_dict()
    assert set(d) == {"label", "confidence", "speech_fraction", "speech_prob", "duration_s", "ms"}
    assert len(ad.FEATURES) == ad._MEAN.size == ad._STD.size == ad._W.size
    assert set(ad.LABELS) == {"speech", "music", "other", "silence"}
