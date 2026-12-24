"""Synthetic test sounds for the audio detector and ear routing (idr0.7.2)."""

import io
import wave

import numpy as np

SR = 16000


def _t(d):
    return np.arange(int(SR * d)) / SR


def tone(f=440.0, d=5.0, a=0.3):
    return (a * np.sin(2 * np.pi * f * _t(d))).astype(np.float32)


def noise(d=5.0, a=0.1, seed=0):
    return (a * np.random.default_rng(seed).standard_normal(int(SR * d))).astype(np.float32)


def silence(d=5.0):
    return np.zeros(int(SR * d), np.float32)


def am_tone(f=200.0, rate=4.0, d=5.0):
    """A pure tone pulsed at a syllable rate: rhythm without a voice."""
    tt = _t(d)
    return (0.3 * np.sin(2 * np.pi * f * tt) * np.clip(np.sin(2 * np.pi * rate * tt), 0, None)).astype(np.float32)


def _harm(f, d, n=6, decay=0.0):
    tt = _t(d)
    x = sum((0.6 ** k) * np.sin(2 * np.pi * f * (k + 1) * tt) for k in range(n))
    return x * np.minimum(1, tt / 0.01) * np.exp(-decay * tt)


def melody(d=6.0, seed=1):
    rng = np.random.default_rng(seed)
    notes = [261.6, 293.7, 329.6, 349.2, 392.0, 440.0, 493.9, 523.3]
    out, n = [], 0
    while n < SR * d:
        f, nd = notes[rng.integers(len(notes))], rng.choice([0.25, 0.5, 0.5, 1.0])
        out.append(_harm(f, nd, decay=1.0) + 0.5 * _harm(f * 1.5, nd, decay=1.0))
        n += out[-1].size
    x = np.concatenate(out)[: int(SR * d)]
    return (0.2 * x / np.abs(x).max()).astype(np.float32)


def speechlike(d=6.0, seed=2):
    """Amplitude-modulated, speech-like: syllables (~4 a second, 120-250 ms)
    of a voiced source with a falling, gliding pitch and a changing vowel band,
    each led by a fricative burst, in phrases with pauses."""
    from scipy.signal import butter, lfilter
    rng = np.random.default_rng(seed)
    n = int(SR * d)
    x = np.zeros(n)
    pos, phr = int(0.2 * SR), 0
    hb, ha = butter(4, 3500 / (SR / 2), btype="high")
    while pos < n - SR // 2:
        if phr >= rng.integers(5, 9):
            pos += int(rng.uniform(0.3, 0.6) * SR)
            phr = 0
            continue
        fl = int(rng.uniform(0.04, 0.09) * SR)
        fric = lfilter(hb, ha, rng.standard_normal(fl)) * 0.3 * np.hanning(fl)
        vl = int(rng.uniform(0.12, 0.25) * SR)
        tt = np.arange(vl) / SR
        f0 = rng.uniform(100, 170) * (1 - 0.25 * tt / tt[-1])
        ph = 2 * np.pi * np.cumsum(f0) / SR
        src = sum((1 / (k + 1)) * np.sin((k + 1) * ph + rng.uniform(0, 6.28)) for k in range(30))
        lo = rng.uniform(300, 800)
        hi = min(lo + rng.uniform(800, 2200), 7000)
        b, a = butter(2, [lo / (SR / 2), hi / (SR / 2)], btype="band")
        seg = np.concatenate([fric, lfilter(b, a, src) * np.hanning(vl)])
        e = min(n, pos + seg.size)
        x[pos:e] += seg[: e - pos]
        pos += seg.size + int(rng.uniform(0.02, 0.08) * SR)
        phr += 1
    x += 0.001 * rng.standard_normal(n)
    return (0.3 * x / np.abs(x).max()).astype(np.float32)


def wav_bytes(x, sr=SR, channels=1):
    """16-bit PCM WAV bytes (stdlib wave), optionally duplicated to stereo."""
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    if channels == 2:
        pcm = np.repeat(pcm, 2)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()
