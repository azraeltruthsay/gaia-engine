#!/usr/bin/env python3
"""Refit / re-measure gaia_engine.audio_detect's speech model (idr0.7.2).

Runs on the CPU in a gaia-core image (numpy, scipy, soundfile, scikit-learn):

  docker run --rm --entrypoint python \\
    -v /gaia/GAIA_Project/gaia-engine:/gaia/GAIA_Project/gaia-engine:ro \\
    -v /gaia/GAIA_Project/knowledge:/gaia/GAIA_Project/knowledge:ro \\
    -v /gaia/gaia-instance/knowledge:/gaia/gaia-instance/knowledge:ro \\
    localhost:5000/gaia-core:local \\
    /gaia/GAIA_Project/gaia-engine/scripts/calibrate_audio_detect.py [--fit] [--probe DIR]

Sets (from the ear curriculum core_ear_v1's items.json; held-out ids never fitted):
  tune  800 LibriSpeech train + 300 more mixed with ESC-50 noise at 5-20 dB
        (speech) vs ESC-50 folds 1-3 and the synthetic tone/noise/silence clips
  held  the 50 held-out dev-clean clips (+ probe s1-s3) vs the 50 held-out
        ESC-50 + 14 synthetic clips (+ probe tone/noise/silence)
  noisy the held-out speech mixed with held-out ESC-50 noise at 10 dB
  wide  500 more LibriSpeech train vs ESC-50 folds 4-5

Without --fit it reports the module's current weights; with --fit it prints
new _MEAN/_STD/_W/_B (paste them into audio_detect.py) and reports those.
ESC-50's vocal classes (coughing, laughing, crying baby, sneezing, breathing,
snoring) count as 'other': the speech ear is for words.
"""
import argparse
import collections
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gaia_engine import audio_detect as ad  # noqa: E402

VOCAL = {"coughing", "laughing", "crying_baby", "sneezing", "breathing", "snoring"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curriculum", default="/gaia/gaia-instance/knowledge/curricula/core_ear_v1")
    ap.add_argument("--probe", default="", help="dir with s1-s3.wav, tone/noise/silence.wav")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--C", type=float, default=1.0)
    a = ap.parse_args()

    it = json.load(open(os.path.join(a.curriculum, "items.json")))
    rng = random.Random(7)
    held = {x["id"] for x in it["test_speech"]} | {x["id"] for x in it["test_sound"]}
    asr = [x for x in it["asr"] if x["id"] not in held]
    rng.shuffle(asr)
    esc = [x for x in it["sound"] if x["kind"] == "esc50" and x["id"] not in held]
    syn = [x for x in it["sound"] if x["kind"] == "synthetic" and x["id"] not in held]
    fold = lambda x: x["id"].split("_")[1][0]  # noqa: E731  esc50_<fold>-...
    esc_tune = [x for x in esc if fold(x) in "123"]
    esc_wide = [x for x in esc if fold(x) in "45"]
    noise_pool = [x for x in esc_tune if x["label"] not in VOCAL]
    rows = []

    def load(path):
        with open(path, "rb") as f:
            return ad.decode_audio(f.read())

    def add(s, xid, truth, group, x):
        d = ad.classify_samples(x, with_features=True)
        rows.append(dict(set=s, id=xid, truth=truth, group=group, feat=d.features, ms=d.ms, dur=d.duration_s))

    def mix(sp, nz, snr):
        n = np.resize(nz, sp.size)
        k = np.sqrt((np.mean(sp ** 2) + 1e-12) / (np.mean(n ** 2) + 1e-12) / 10 ** (snr / 10))
        return (sp + n * k).astype(np.float32)

    esc_group = lambda x: "esc_vocal" if x["label"] in VOCAL else "esc"  # noqa: E731
    for x in asr[:800]:
        add("tune", x["id"], "speech", "libri", load(x["wav"]))
    for x in asr[800:1100]:
        nz = noise_pool[rng.randrange(len(noise_pool))]
        add("tune", x["id"] + "+noise", "speech", "libri+esc_noise",
            mix(load(x["wav"]), load(nz["wav"]), rng.uniform(5, 20)))
    for x in esc_tune:
        add("tune", x["id"], "other", esc_group(x), load(x["wav"]))
    for x in syn:
        add("tune", x["id"], "silence" if x["label"] == "silence" else "other", "synthetic", load(x["wav"]))
    for x in it["test_speech"]:
        add("held", x["id"], "speech", "libri_dev", load(x["wav"]))
    for x in it["test_sound"]:
        if x["kind"] == "esc50":
            add("held", x["id"], "other", esc_group(x), load(x["wav"]))
        elif x["kind"] == "synthetic":
            add("held", x["id"], "silence" if x["label"] == "silence" else "other", "synthetic", load(x["wav"]))
    if a.probe:
        for s in ("s1", "s2", "s3"):
            add("held", s, "speech", "probe_tts", load(os.path.join(a.probe, s + ".wav")))
        for s in ("tone", "noise", "silence"):
            add("held", s, "silence" if s == "silence" else "other", "probe_synth",
                load(os.path.join(a.probe, s + ".wav")))
    hesc = [x for x in it["test_sound"] if x["kind"] == "esc50" and x["label"] not in VOCAL]
    for i, x in enumerate(it["test_speech"]):
        add("noisy", x["id"] + "+noise", "speech", "libri_dev+esc_10dB",
            mix(load(x["wav"]), load(hesc[i % len(hesc)]["wav"]), 10.0))
    for x in asr[1100:1600]:
        add("wide", x["id"], "speech", "libri", load(x["wav"]))
    for x in esc_wide:
        add("wide", x["id"], "other", esc_group(x), load(x["wav"]))

    if a.fit:
        from sklearn.linear_model import LogisticRegression
        tr = [r for r in rows if r["set"] == "tune" and r["feat"] and not ad._is_silence(r["feat"])]
        X = np.array([[r["feat"][k] for k in ad.FEATURES] for r in tr])
        y = np.array([r["truth"] == "speech" for r in tr])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        m = LogisticRegression(C=a.C, max_iter=5000, class_weight="balanced").fit((X - mu) / sd, y)
        ad._MEAN, ad._STD, ad._W, ad._B = mu, sd, m.coef_[0], float(m.intercept_[0])
        for name, v in (("_MEAN", mu), ("_STD", sd), ("_W", m.coef_[0])):
            print(f"{name} = np.array({np.round(v, 6).tolist()})")
        print(f"_B = {float(m.intercept_[0]):.6f}")

    def label(f):
        if f is None or ad._is_silence(f):
            return "silence"
        p, ms = ad.speech_probability(f), ad._music_score(f)
        if p >= ad.SPEECH_THRESHOLD and not (ms >= 0.8 and p < 0.95):
            return "speech"
        return "music" if ms >= 0.5 else "other"

    for s in ("tune", "held", "noisy", "wide"):
        rs = [r for r in rows if r["set"] == s]
        tab = collections.defaultdict(collections.Counter)
        for r in rs:
            tab[r["group"]][label(r["feat"])] += 1
        print(f"\n== {s} (n={len(rs)})\n  {'group':22s} {'n':>4s} " + " ".join(f"{x:>7s}" for x in ad.LABELS))
        for g, c in sorted(tab.items()):
            print(f"  {g:22s} {sum(c.values()):4d} " + " ".join(f"{c[x]:7d}" for x in ad.LABELS))
        sp = [r for r in rs if r["truth"] == "speech"]
        ns = [r for r in rs if r["truth"] != "speech"]
        if sp:
            print(f"  speech recall {np.mean([label(r['feat']) == 'speech' for r in sp]):.3f}")
        if ns:
            bad = [r["id"] for r in ns if label(r["feat"]) == "speech"]
            print(f"  non-speech -> speech {len(bad)}/{len(ns)} = {len(bad) / len(ns):.3f} {' '.join(bad[:10])}")
    ms = [r["ms"] / max(r["dur"], 1e-3) * 10 for r in rows]
    print(f"\nms per 10 s of audio (features + windows): median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f}")


if __name__ == "__main__":
    main()
