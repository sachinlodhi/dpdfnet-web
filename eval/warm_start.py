"""Cold vs warm start on the VoiceBank+DEMAND test set (short utterances, 2-3 s each).

Every other run starts each file from a fresh denoiser state, so the first part of every short
utterance is processed while the model is still adapting. A live microphone stream is warm.
This script compares, per file:
  cold  JS fp32 as everywhere else (js_denoise.mjs)
  warm  JS fp32 after 2 s of the file's own noise (js_denoise.mjs --warmup 2)
on quality (whole file, first second, rest) and on Vosk WER (whole utterance, and the errors
on the first two reference words vs the rest). Noisy and cold Vosk transcripts come from
results/asr_vosk_vbd.json; this script transcribes the warm outputs.

Writes eval/results/warm_start_vbd.json. Usage:
  node eval/js_denoise.mjs --sets vbd --variants fp32 --warmup 2
  python eval/warm_start.py --vosk-model DIR
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling modules, also under python -I

import jiwer  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import asr  # noqa: E402
from metrics import scores, si_snr  # noqa: E402
from pystoi import stoi  # noqa: E402
from report import norm_en  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, WORK, RESULTS = HERE / "data", HERE / "work", HERE / "results"
LOOKAHEAD = 480


def position_errors(ref, hyp, first=2):
    """(errors, words) on the first `first` reference words and on the rest."""
    if not ref:
        return [0, 0], [0, 0]
    o = jiwer.process_words(ref, hyp if hyp else "")
    err, words = [0, 0], [0, 0]
    n = len(ref.split())
    words[0], words[1] = min(first, n), max(0, n - first)
    for c in o.alignments[0]:
        if c.type == "equal":
            continue
        if c.type == "insert":
            err[0 if c.ref_start_idx < first else 1] += c.hyp_end_idx - c.hyp_start_idx
        else:
            for p in range(c.ref_start_idx, c.ref_end_idx):
                err[0 if p < first else 1] += 1
    return err, words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vosk-model", required=True)
    a = ap.parse_args()
    manifest = [it for it in json.loads((DATA / "manifest.json").read_text()) if it["set"] == "vbd"]
    hyps = {r["id"]: r["hyp"] for r in json.loads((RESULTS / "asr_vosk_vbd.json").read_text())}
    asr.init("vosk", a.vosk_model)
    out = []
    for k, it in enumerate(manifest):
        clean, _ = sf.read(DATA / it["clean"], dtype="float32")
        noisy, _ = sf.read(DATA / it["noisy"], dtype="float32")
        n = len(noisy)
        sig = {"noisy": noisy}
        for name, d in (("cold", "js_fp32"), ("warm", "js_fp32_warm")):
            sig[name] = np.fromfile(WORK / "out" / d / "vbd" / f"{it['id']}.f32", dtype="<f4")[LOOKAHEAD:LOOKAHEAD + n]
        warm_hyp = asr.ENGINE(sig["warm"], "en")
        ref = norm_en(it["text"])
        rec = {"id": it["id"], "snr": it["snr"], "seconds": n / 16000, "hyp_warm": warm_hyp, "quality": {}, "segments": {}, "words": {}}
        for name, s in sig.items():
            rec["quality"][name] = scores(clean, s)
            rec["segments"][name] = {
                "first_1s": {"si_snr": si_snr(clean[:16000], s[:16000]), "stoi": float(stoi(clean[:16000], s[:16000], 16000))},
                "rest": {"si_snr": si_snr(clean[16000:], s[16000:]), "stoi": float(stoi(clean[16000:], s[16000:], 16000))} if n > 32000 else None,
            }
            hyp = warm_hyp if name == "warm" else hyps[it["id"]]["noisy" if name == "noisy" else "js_fp32"]
            e, w = position_errors(ref, norm_en(hyp))
            rec["words"][name] = {"err_first2": e[0], "err_rest": e[1], "n_first2": w[0], "n_rest": w[1]}
        out.append(rec)
        if k % 100 == 0:
            print(f"{k + 1}/{len(manifest)}", flush=True)
    (RESULTS / "warm_start_vbd.json").write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", len(out))


if __name__ == "__main__":
    main()
