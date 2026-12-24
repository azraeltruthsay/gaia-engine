"""What kind of sound is this? A fast CPU detector for routing audio to an ear.

GAIA_Project idr0.7.2: Core's speech "ear" adapter halves her transcription
error, but on a dog, rain or a tone it makes her say someone is speaking. So
the engine listens first: each audio input is classified as

    speech | music | other | silence

and only then is the matching ear (if any) attached (``cpp/backend.py``).

numpy + scipy only (soundfile, when present, decodes MP3/FLAC/OGG; plain PCM
WAV decodes without it), no network, no model files, no GAIA imports. About
20 ms per 10 s clip on one core (decode included; features alone ~8 ms).

How it decides
--------------
Frames of 32 ms every 10 ms. For each frame: energy, spectral flatness and
centroid, the share of energy above 4 kHz, and a voicing estimate (the
normalised autocorrelation peak at a pitch of 70-400 Hz). From those, a clip
gets a dozen numbers: how much of it is active, how much of the active part is
voiced, how the pitch moves (speech glides over ~0.1-0.4 octave; a tone holds
still), how long the voiced runs are and how often they start (syllables:
~3-6 a second, 0.1-0.3 s each), how strongly the speech band's loudness is
modulated at 2-8 Hz (the syllable rhythm), how many frames are near-silent
pauses, and so on.

* silence: almost nothing above the floor (peak and active-frame tests).
* speech: a logistic model on those numbers (weights below), fitted on the
  ear curriculum's tuning clips (LibriSpeech train + ESC-50 folds 1-3 +
  synthetic tones and noise + speech mixed with ESC-50 noise), never on the
  held-out set; scripts/calibrate_audio_detect.py refits and re-measures it.
  ESC-50's vocal sounds (coughing, laughing, crying, sneezing, breathing,
  snoring) are *not* speech: the speech ear is for words. One sinusoid at a
  time (a beep, a pulsed tone) is never speech.
* music: sounding nearly all the time, mostly tonal, notes held and several
  of them; also wins over a speech verdict that isn't overwhelming (p<0.95).
  Uncalibrated: there is no labelled music in our clips yet (and no music
  ear); it is tested on synthetic melodies and chords.
* other: everything else (animals, weather, machines, noise, single tones,
  sweeps, vocal non-speech).

Measured 2026-12-23 (held-out: 50 LibriSpeech dev-clean + 3 TTS clips vs 50
ESC-50 + 14 synthetic + tone/noise/silence): speech recall 53/53, non-speech
called speech 1/67 (a crying baby); ESC-50 folds 4-5 + 500 more LibriSpeech:
recall 0.986, non-speech called speech 0.017. Noisy speech (10 dB SNR) is
the weak spot: recall 0.90.

``speech_fraction`` is the share of 2 s windows (1 s apart) the same model
calls speech: how much of the clip is speech, not how sure it is.
"""

from __future__ import annotations

import io
import math
import struct
import time
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

SR = 16000
FRAME = 512            # 32 ms
HOP = 160              # 10 ms
NFFT = 1024
MAX_SECONDS = 120.0    # longer inputs: the first two minutes decide
LABELS = ("speech", "music", "other", "silence")

_F0_MIN, _F0_MAX = 70.0, 400.0
_LAG_MIN, _LAG_MAX = int(SR / _F0_MAX), int(SR / _F0_MIN)   # 40 .. 228
_VOICED_ACF = 0.45     # normalised autocorrelation peak that counts as voiced
_SILENCE_DBFS = -55.0  # a clip whose loud frames stay below this is silence


@dataclass
class Detection:
    label: str                 # speech | music | other | silence
    confidence: float          # 0..1, for the chosen label
    speech_fraction: float     # share of 2 s windows that are speech
    speech_prob: float         # the speech model's clip-level probability
    duration_s: float
    ms: float                  # time spent classifying (decode included)
    features: Optional[dict] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d.get("features") is None:
            d.pop("features", None)
        return d


# ── decoding ─────────────────────────────────────────────────────────────────

def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR or x.size == 0:
        return x
    from scipy.signal import resample_poly
    g = math.gcd(int(sr), SR)
    return resample_poly(x, SR // g, int(sr) // g).astype(np.float32)


def _decode_wav_pcm(data: bytes):
    """Minimal RIFF/WAVE reader (PCM 8/16/24/32-bit, float 32/64)."""
    if len(data) < 12 or data[:4] not in (b"RIFF", b"RF64") or data[8:12] != b"WAVE":
        return None
    pos, fmt, fmt_body, raw = 12, None, b"", None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            if len(body) < 16:
                return None
            fmt, fmt_body = struct.unpack("<HHIIHH", body[:16]), body
        elif cid == b"data":
            raw = body
            break
        pos += 8 + size + (size & 1)
    if fmt is None or raw is None:
        return None
    tag, ch, sr, _, _, bits = fmt
    if tag == 0xFFFE and len(fmt_body) >= 26:   # WAVE_FORMAT_EXTENSIBLE: the subformat's tag
        tag = struct.unpack("<H", fmt_body[24:26])[0]
    if tag not in (1, 3) or bits <= 0 or ch <= 0:
        return None
    if tag == 3:
        x = np.frombuffer(raw[: len(raw) // (bits // 8) * (bits // 8)],
                          dtype="<f4" if bits == 32 else "<f8").astype(np.float32)
    elif bits == 16:
        x = np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    elif bits == 8:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif bits == 24:
        b = np.frombuffer(raw[: len(raw) // 3 * 3], dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif bits == 32:
        x = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        return None
    if ch > 1:
        x = x[: x.size // ch * ch].reshape(-1, ch).mean(axis=1)
    return x, int(sr)


def decode_audio(data: bytes) -> np.ndarray:
    """File bytes (WAV / MP3 / FLAC / OGG) -> float32 mono at 16 kHz, as
    gaia_cpp's projector receives it. Raises ValueError if it can't decode."""
    if not data:
        raise ValueError("empty audio")
    out = None
    try:
        import soundfile as sf
        x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        out = (x.mean(axis=1), int(sr))
    except Exception:   # noqa: BLE001 - no soundfile, or a format it can't read
        out = _decode_wav_pcm(data)
    if out is None:
        raise ValueError("undecodable audio")
    x, sr = out
    x = np.ascontiguousarray(x, dtype=np.float32)
    if sr <= 0:
        raise ValueError("bad sample rate")
    x = x[: int(MAX_SECONDS * sr)]
    return _resample(x, sr)


# ── frame analysis ───────────────────────────────────────────────────────────

_WIN = np.hanning(FRAME).astype(np.float32)
_WIN_POW = float(np.mean(_WIN * _WIN))
_ABSENT_DB = -100.0    # frames this quiet are digital silence / padding, not sound
_WIN_ACF = None


def _win_acf() -> np.ndarray:
    global _WIN_ACF
    if _WIN_ACF is None:
        w = np.fft.irfft(np.abs(np.fft.rfft(_WIN, NFFT)) ** 2)[: _LAG_MAX + 1]
        _WIN_ACF = (w / w[0]).astype(np.float32)
    return _WIN_ACF


def _frames(x: np.ndarray) -> np.ndarray:
    if x.size < FRAME:
        x = np.pad(x, (0, FRAME - x.size))
    n = 1 + (x.size - FRAME) // HOP
    return np.lib.stride_tricks.as_strided(x, shape=(n, FRAME), strides=(x.strides[0] * HOP, x.strides[0]))


def _frame_arrays(x: np.ndarray) -> dict:
    fr = _frames(x) * _WIN
    # Frame power in dBFS (a full-scale sine is -3 dB); digital zero is -120.
    energy_db = 10.0 * np.log10(np.mean(fr * fr, axis=1) / _WIN_POW + 1e-12)
    spec = np.fft.rfft(fr, NFFT, axis=1)
    pw = (spec.real ** 2 + spec.imag ** 2).astype(np.float32) + 1e-12
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)

    band = (freqs >= 100) & (freqs <= 4000)
    pb = pw[:, band]
    flat = np.exp(np.mean(np.log(pb), axis=1)) / np.mean(pb, axis=1)
    centroid = (pw * freqs).sum(axis=1) / pw.sum(axis=1)
    hf = pw[:, freqs >= 4000].sum(axis=1) / pw.sum(axis=1)
    sb = (freqs >= 300) & (freqs <= 3400)
    speech_band_db = 10.0 * np.log10(pw[:, sb].sum(axis=1) + 1e-12)
    sb_share = pw[:, sb].sum(axis=1) / pw.sum(axis=1)
    # Crest: the frame's peak sample over its RMS (clicks and drops are spiky).
    raw = _frames(x)
    crest = np.max(np.abs(raw), axis=1) / (np.sqrt(np.mean(raw * raw, axis=1)) + 1e-9)

    # Voicing: normalised autocorrelation (window-corrected) peak in 70-400 Hz.
    acf = np.fft.irfft(pw, NFFT, axis=1)[:, : _LAG_MAX + 1]
    acf = acf / np.maximum(acf[:, :1], 1e-12)
    acf = acf / np.maximum(_win_acf(), 1e-3)
    seg = acf[:, _LAG_MIN:_LAG_MAX + 1]
    li = np.argmax(seg, axis=1)
    peak = seg[np.arange(seg.shape[0]), li]
    # A maximum on the edge of the pitch range is no pitch (a click, a rumble).
    peak = np.where((li > 0) & (li < seg.shape[1] - 1), peak, 0.0)
    f0 = SR / (li + _LAG_MIN).astype(np.float32)

    # Spectral flux of the log spectrum (onsets / changes).
    lp = np.log(pw[:, band])
    flux = np.r_[0.0, np.sqrt(np.mean(np.diff(lp, axis=0) ** 2, axis=1))] if lp.shape[0] > 1 else np.zeros(1)

    # Number of strong spectral peaks (polyphony / tonal richness) per frame.
    lpk = 10 * np.log10(pb)
    mx = lpk.max(axis=1, keepdims=True)
    loc = (lpk[:, 1:-1] > lpk[:, :-2]) & (lpk[:, 1:-1] > lpk[:, 2:]) & (lpk[:, 1:-1] > mx - 20)
    npeaks = loc.sum(axis=1)
    # Dominant frequency, and how alike each frame's spectrum is to the one
    # before (music: notes held, then changed; a sweep never holds).
    dom = freqs[band][np.argmax(pb, axis=1)]
    mag = np.sqrt(pb)
    mag = mag / (np.linalg.norm(mag, axis=1, keepdims=True) + 1e-12)
    sim = np.r_[0.0, np.sum(mag[1:] * mag[:-1], axis=1)] if mag.shape[0] > 1 else np.zeros(1)
    return {"energy_db": energy_db, "flat": flat, "centroid": centroid, "hf": hf,
            "sb_db": speech_band_db, "sb_share": sb_share, "crest": crest, "acf_peak": peak, "f0": f0, "flux": flux, "npeaks": npeaks, "dom": dom, "sim": sim}


def _runs(mask: np.ndarray):
    """(start, length) of each run of True."""
    if mask.size == 0:
        return np.zeros(0, int), np.zeros(0, int)
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return starts, ends - starts


FEATURES = ("act", "vfrac", "f0_std", "f0_med", "mod_ratio", "low_energy", "flat_mean",
            "flat_std", "cent_mean", "cent_std", "vrun_mean", "vonset_rate", "hf_mean",
            "flux_mean", "f0_jump", "burst", "sb_share", "crest", "crest_hi")


def _features(fa: dict, lo: int = 0, hi: Optional[int] = None) -> dict:
    sl = slice(lo, hi)
    e_all = fa["energy_db"][sl]
    present = e_all > _ABSENT_DB          # padding / gated digital silence doesn't count
    e = e_all[present]
    n = e.size
    peak_db = float(np.percentile(e, 98)) if n else -120.0
    floor_db = float(np.percentile(e, 10)) if n else -120.0
    # Active: clearly above the clip's floor; a steady sound is active throughout.
    thr = max(min(floor_db + 6.0, peak_db - 6.0), peak_db - 40.0, _SILENCE_DBFS - 10.0)
    active = present & (e_all > thr)
    act = float(active.sum() / n) if n else 0.0
    acf_peak, f0 = fa["acf_peak"][sl], fa["f0"][sl]
    voiced = active & (acf_peak > _VOICED_ACF)
    vfrac = float(voiced.sum() / max(active.sum(), 1))
    lf0 = np.log2(f0[voiced]) if voiced.any() else np.zeros(0)
    f0_std = float(np.std(lf0)) if lf0.size > 2 else 0.0
    f0_med = float(np.median(lf0) - np.log2(150.0)) if lf0.size else 0.0
    # Octave-scale jumps between consecutive voiced frames (pitch tracking breaks).
    vi = np.flatnonzero(voiced)
    if vi.size > 2:
        cons = np.diff(vi) == 1
        dj = np.abs(np.diff(np.log2(f0[vi])))[cons]
        f0_jump = float(np.mean(dj > 0.15)) if dj.size else 0.0
    else:
        f0_jump = 0.0

    _, alens = _runs(active)
    burst = float(np.mean(alens < 5)) if alens.size else 0.0   # active runs < 50 ms
    starts, lens = _runs(voiced)
    keep = lens >= 3   # >= 30 ms
    vrun_mean = float(np.mean(lens[keep]) * HOP / SR) if keep.any() else 0.0
    active_s = max(active.sum() * HOP / SR, 1e-3)
    vonset_rate = float(keep.sum() / active_s) if active.any() else 0.0

    # Syllable rhythm: modulation spectrum of the speech-band loudness.
    sb = fa["sb_db"][sl][present]
    mod_ratio = 0.0
    if sb.size >= 64:
        env = np.maximum(sb, sb.max() - 50.0)
        env = env - env.mean()
        m = np.abs(np.fft.rfft(env * np.hanning(env.size))) ** 2
        mf = np.fft.rfftfreq(env.size, HOP / SR)
        num = m[(mf >= 2.0) & (mf <= 8.0)].sum()
        den = m[(mf >= 0.5) & (mf <= 25.0)].sum() + 1e-9
        mod_ratio = float(num / den)

    mean_lin = np.mean(10 ** (e / 10)) if n else 0.0
    low_energy = float(np.mean(10 ** (e / 10) < 0.5 * mean_lin)) if n else 0.0
    fl = fa["flat"][sl][active] if active.any() else np.zeros(1)
    ce = fa["centroid"][sl][active] / 1000.0 if active.any() else np.zeros(1)
    hfv = fa["hf"][sl][active] if active.any() else np.zeros(1)
    fx = fa["flux"][sl][active] if active.any() else np.zeros(1)
    sbs = fa["sb_share"][sl][active] if active.any() else np.zeros(1)
    cr = fa["crest"][sl][active] if active.any() else np.zeros(1)
    return {
        "act": act, "vfrac": vfrac, "f0_std": f0_std, "f0_med": f0_med, "mod_ratio": mod_ratio,
        "low_energy": low_energy, "flat_mean": float(np.mean(fl)), "flat_std": float(np.std(fl)),
        "cent_mean": float(np.mean(ce)), "cent_std": float(np.std(ce)), "vrun_mean": vrun_mean,
        "vonset_rate": vonset_rate, "hf_mean": float(np.mean(hfv)), "flux_mean": float(np.mean(fx)),
        "f0_jump": f0_jump, "burst": burst, "sb_share": float(np.mean(sbs)),
        "crest": float(np.median(cr)), "crest_hi": float(np.mean(cr > 6.0)),
        **_tonal_stats(fa, sl, active),
        "_peak_db": peak_db, "_npeaks": float(np.median(fa["npeaks"][sl][active])) if active.any() else 0.0,
        "_n": n,
    }


def _tonal_stats(fa: dict, sl: slice, active: np.ndarray) -> dict:
    """For the music test: how much is tonal, whether notes are held, and
    whether they change (a tone holds one; a sweep never holds)."""
    tonal = active & (fa["flat"][sl] < 0.1)
    tfrac = float(tonal.sum() / max(active.sum(), 1))
    ti = np.flatnonzero(tonal)
    if ti.size < 10:
        return {"_tonal": tfrac, "_steady": 0.0, "_notes": 0.0}
    ld = np.log2(fa["dom"][sl][ti])
    cons = np.r_[False, np.diff(ti) == 1]
    steady = float(np.mean(fa["sim"][sl][ti][cons] > 0.9)) if cons.any() else 0.0
    # Distinct held pitches: semitone bins holding >= 5% of the tonal frames.
    bins = np.round(ld * 12).astype(int)
    _, counts = np.unique(bins, return_counts=True)
    notes = float(np.sum(counts >= 0.05 * ti.size))
    return {"_tonal": tfrac, "_steady": steady, "_notes": notes}


# ── the speech model ─────────────────────────────────────────────────────────
# Logistic regression on standardised FEATURES; fitted by
# scripts/calibrate_audio_detect.py --fit on 2026-12-23 (scikit-learn LogisticRegression, C=1,
# balanced classes) on the ear curriculum's tuning clips: 800 LibriSpeech
# train + 300 of them mixed with ESC-50 noise at 5-20 dB SNR (speech) against
# ESC-50 folds 1-3 (1163, vocal sounds included) and 146 synthetic clips; the
# held-out set and folds 4-5 were never fitted on. Order follows FEATURES.
_MEAN = np.array([
    0.690451, 0.641222, 0.558116, -0.029660, 0.387412, 0.533711,
    0.099187, 0.077885, 1.180009, 0.825719, 0.174372, 4.157795,
    0.086016, 1.774174, 0.358829, 0.360634, 0.505483, 2.955311,
    0.028160,
])
_STD = np.array([
    0.185828, 0.269340, 0.215554, 0.560194, 0.185672, 0.218607,
    0.093415, 0.042564, 0.857661, 0.553701, 0.262688, 2.441963,
    0.122657, 0.204448, 0.249573, 0.262770, 0.255390, 0.681104,
    0.069542,
])
_W = np.array([
    0.093281, 2.982089, 0.850994, -0.065262, 0.930163, -0.799586,
    -2.440344, 1.835234, -2.678986, 3.504299, -1.041285, -0.452829,
    -0.661783, -0.180411, -2.052766, -1.121223, -0.597067, 1.909904,
    -1.356439,
])
_B = -2.191549
SPEECH_THRESHOLD = 0.5


def speech_probability(feat: dict) -> float:
    """The model's probability that these features are speech. One sinusoid
    at a time (a beep, a pulsed tone: a single spectral peak) is never a
    voice, whatever its rhythm."""
    v = np.array([feat[k] for k in FEATURES], dtype=np.float64)
    z = float(np.dot((v - _MEAN) / _STD, _W) + _B)
    p = 1.0 / (1.0 + math.exp(-max(min(z, 40.0), -40.0)))
    if feat.get("_npeaks", 2.0) <= 1.0:
        p = min(p, 0.05)
    return p


def _is_silence(feat: dict) -> bool:
    return feat["_peak_db"] < _SILENCE_DBFS or feat["act"] < 0.02


def _ramp(x: float, lo: float, hi: float) -> float:
    return min(max((x - lo) / (hi - lo), 0.0), 1.0)


def _music_score(feat: dict) -> float:
    """0..1: sounding nearly all the time, mostly tonal, notes held (frame
    spectra alike) and several of them (or several at once). A pure tone (one
    note), a sweep (never held), noise (not tonal) and most calls and cries
    (intermittent) score low. Only consulted once the speech model has said
    no. Heuristic: no labelled music in our clips yet (and no music ear); on
    ESC-50 about 2-3% of non-speech clips pass it (church bells, sirens,
    alarms)."""
    return float(_ramp(feat["act"], 0.65, 0.85) * _ramp(feat["_tonal"], 0.7, 0.9)
                 * _ramp(feat["_steady"], 0.7, 0.9)
                 * max(_ramp(feat["_notes"], 2.0, 4.0), _ramp(feat["_npeaks"], 4.0, 6.0)))


def classify_samples(x: np.ndarray, *, with_features: bool = False, t0: Optional[float] = None) -> Detection:
    """Classify float32 mono 16 kHz samples."""
    t0 = time.perf_counter() if t0 is None else t0
    x = np.asarray(x, dtype=np.float32)
    dur = x.size / SR
    if x.size < FRAME or not np.any(x):
        return Detection("silence", 1.0, 0.0, 0.0, dur, (time.perf_counter() - t0) * 1000)
    fa = _frame_arrays(x)
    feat = _features(fa)
    if _is_silence(feat):
        return Detection("silence", 1.0, 0.0, 0.0, dur, (time.perf_counter() - t0) * 1000,
                         feat if with_features else None)
    p = speech_probability(feat)

    # speech fraction: 2 s windows every 1 s (one window for short clips)
    n = fa["energy_db"].size
    win, step = 200, 100
    if n <= win:
        frac = 1.0 if p >= SPEECH_THRESHOLD else 0.0
    else:
        hits = tot = 0
        for lo in range(0, n - win + 1, step):
            fw = _features(fa, lo, lo + win)
            tot += 1
            if not _is_silence(fw) and fw["act"] >= 0.1 and speech_probability(fw) >= SPEECH_THRESHOLD:
                hits += 1
        frac = hits / max(tot, 1)

    # Clearly musical and not overwhelmingly speech-like: music (a melody of
    # plucked notes can look syllabic; no real clip in our sets moved).
    ms = _music_score(feat)
    if p >= SPEECH_THRESHOLD and not (ms >= 0.8 and p < 0.95):
        label, conf = "speech", p
    elif ms >= 0.5:
        label, conf = "music", ms * (1.0 - min(p, 0.5))
    else:
        label, conf = "other", (1.0 - p) * (1.0 - ms)
    return Detection(label, round(float(conf), 4), round(float(frac), 4), round(float(p), 4), round(dur, 3),
                     round((time.perf_counter() - t0) * 1000, 2), feat if with_features else None)


def classify_audio(data: bytes, *, with_features: bool = False) -> Detection:
    """Classify an audio file's bytes (WAV/MP3/FLAC/OGG). Undecodable input
    is 'other' with confidence 0 (so it never selects an ear for speech)."""
    t0 = time.perf_counter()
    try:
        x = decode_audio(data)
    except Exception:   # noqa: BLE001
        return Detection("other", 0.0, 0.0, 0.0, 0.0, round((time.perf_counter() - t0) * 1000, 2))
    return classify_samples(x, with_features=with_features, t0=t0)
