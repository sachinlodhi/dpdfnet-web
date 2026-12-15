"""Does the denoiser turn down the start of speech? (VoiceBank+DEMAND, JS fp32, cold and warm.)

Per utterance, in 10 ms frames of the clean recording, relative to its loudest frame:
  lead   the quiet sound just before speech: from the first frame within 30 dB of the peak up to
         the first frame within 20 dB (breaths, lip noise, weak initial consonants; may be empty)
  onset  the first 150 ms from the first frame within 20 dB of the peak
  later  frames within 20 dB of the peak from 300 ms after that
and reports the median over files of the output/clean level ratio (dB) in each region.
The noisy/clean ratio is the control. Needs work/out/js_fp32 and work/out/js_fp32_warm
(js_denoise.mjs, with and without --warmup 2).
Writes eval/results/onset_level_vbd.json. Usage: python eval/onset_level.py
"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
DATA, WORK, RESULTS = HERE / "data", HERE / "work", HERE / "results"
LOOKAHEAD, FRAME = 480, 160


def frames_db(x):
    n = len(x) // FRAME * FRAME
    return 10 * np.log10(np.mean(x[:n].astype(np.float64).reshape(-1, FRAME) ** 2, axis=1) + 1e-12)


def ratio_db(a, b, idx):
    fa = a[: len(a) // FRAME * FRAME].astype(np.float64).reshape(-1, FRAME)[idx]
    fb = b[: len(b) // FRAME * FRAME].astype(np.float64).reshape(-1, FRAME)[idx]
    return float(10 * np.log10(np.sum(fa ** 2) / np.sum(fb ** 2)))


def main():
    out = []
    for it in json.loads((DATA / "manifest.json").read_text()):
        if it["set"] != "vbd":
            continue
        clean, _ = sf.read(DATA / it["clean"], dtype="float32")
        noisy, _ = sf.read(DATA / it["noisy"], dtype="float32")
        n = len(clean)
        e = frames_db(clean)
        weak, strong = int(np.argmax(e > e.max() - 30)), int(np.argmax(e > e.max() - 20))
        lead = np.arange(weak, strong)
        onset = np.arange(strong, min(strong + 15, len(e)))
        later = np.array([i for i in range(strong + 30, len(e)) if e[i] > e.max() - 20])
        if len(later) < 10:
            continue
        rec = {"id": it["id"], "snr": it["snr"], "onset_s": strong * FRAME / 16000, "lead_ms": len(lead) * 10}
        sigs = {"noisy": noisy}
        for name, d in (("cold", "js_fp32"), ("warm", "js_fp32_warm")):
            sigs[name] = np.fromfile(WORK / "out" / d / "vbd" / f"{it['id']}.f32", dtype="<f4")[LOOKAHEAD:LOOKAHEAD + n]
        for name, s in sigs.items():
            rec[name] = {"lead_db": ratio_db(s, clean, lead) if len(lead) else None,
                         "onset_db": ratio_db(s, clean, onset), "later_db": ratio_db(s, clean, later)}
        out.append(rec)
    (RESULTS / "onset_level_vbd.json").write_text(json.dumps(out, separators=(",", ":")))
    for band in ["all", 2.5, 7.5, 12.5, 17.5]:
        rs = [r for r in out if band == "all" or r["snr"] == band]
        med = {k: {reg: round(float(np.median([r[k][reg] for r in rs if r[k][reg] is not None])), 2) for reg in ("lead_db", "onset_db", "later_db")}
               for k in ("noisy", "cold", "warm")}
        print(band, len(rs), "files with a lead:", sum(r["lead_ms"] > 0 for r in rs), "median lead ms:", np.median([r["lead_ms"] for r in rs]), med)


if __name__ == "__main__":
    main()
