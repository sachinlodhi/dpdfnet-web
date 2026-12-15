"""Quality metrics per file: PESQ (wideband), STOI, ESTOI, SI-SNR against the clean reference.

Variants scored (when present): noisy, py_enh_fp32 / py_enh_qint8 (fast-dpdfnet enhance()),
js_fp32 / js_qint8 (js_denoise.mjs), ceva_baseline (Ceva's own published DPDFNet output).

Alignment: fast-dpdfnet's enhance() and the JS stream drop 320 samples, but the output still
lags the input by 480 more (measured below, per file, by cross-correlation with the clean
reference). Scores are computed on the re-aligned output ("aligned"); for js_fp32 the
as-trimmed alignment is scored too ("as_trimmed"), to show what the 30 ms offset costs.
Also records the output/input RMS ratio (whole file, and over speech-active frames).

Writes eval/results/quality_<set>.json.
Usage: python eval/metrics.py [--sets ceva,vbd,vbd_remix] [--workers 6]
"""

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one core per worker process

from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from pesq import pesq  # noqa: E402
from pystoi import stoi  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, WORK, RESULTS = HERE / "data", HERE / "work", HERE / "results"
LOOKAHEAD = 480
MAX_LAG = 2000


def load(path):
    if str(path).endswith(".f32"):
        return np.fromfile(path, dtype="<f4")
    x, sr = sf.read(path, dtype="float32")
    assert sr == 16000, path
    return x if x.ndim == 1 else x.mean(axis=1)


def lag_of(ref, sig):
    """Lag (samples) of sig behind ref at the cross-correlation peak, and the normalised peak."""
    n = min(len(ref), len(sig))
    a, b = ref[:n].astype(np.float64), sig[:n].astype(np.float64)
    r = fftconvolve(b, a[::-1], mode="full")[n - 1 - MAX_LAG:n + MAX_LAG]
    k = int(np.argmax(r))
    return k - MAX_LAG, float(r[k] / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-20))


def si_snr(ref, est):
    ref = ref.astype(np.float64) - ref.mean()
    est = est.astype(np.float64) - est.mean()
    s = np.dot(est, ref) / (np.dot(ref, ref) + 1e-20) * ref
    return float(10 * np.log10(np.sum(s * s) / (np.sum((est - s) ** 2) + 1e-20)))


def active_mask(clean, frame=160, below_peak_db=40):
    n = len(clean) // frame * frame
    e = 10 * np.log10(np.mean(clean[:n].reshape(-1, frame).astype(np.float64) ** 2, axis=1) + 1e-12)
    return np.repeat(e > e.max() - below_peak_db, frame), n


def scores(clean, sig):
    out = {"si_snr": si_snr(clean, sig), "stoi": float(stoi(clean, sig, 16000)),
           "estoi": float(stoi(clean, sig, 16000, extended=True))}
    try:
        out["pesq"] = float(pesq(16000, clean, sig, "wb"))
    except Exception as e:  # PESQ refuses some inputs (no utterances found)
        out["pesq"], out["pesq_error"] = None, type(e).__name__
    return out


def rms(x):
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-20))


def one(it):
    clean = load(DATA / it["clean"])
    noisy = load(DATA / it["noisy"])
    n = len(noisy)
    assert len(clean) == n, it["id"]
    mask, m = active_mask(clean)
    rec = {k: it[k] for k in ("set", "id", "noise", "snr") if k in it}
    rec["language"] = it.get("language", "english")
    rec["seconds"] = n / 16000
    rec["variants"] = {"noisy": {**scores(clean, noisy), "lag": lag_of(clean, noisy)[0]}}
    sigs = {}
    for v in ("py_enh_fp32", "py_enh_qint8", "js_fp32", "js_qint8"):
        p = WORK / "out" / v / it["set"] / f"{it['id']}.f32"
        if p.exists():
            sigs[v] = load(p)
    if "ceva_baseline" in it:
        sigs["ceva_baseline"] = load(DATA / it["ceva_baseline"])
    for v, s in sigs.items():
        lag, peak = lag_of(clean, s[:n])
        shift = 0 if v == "ceva_baseline" else LOOKAHEAD
        aligned = s[shift:shift + n]
        if len(aligned) < n:  # enhance() returns only N samples: the last 480 are missing
            aligned = np.concatenate([aligned, np.zeros(n - len(aligned), np.float32)])
        r = {**scores(clean, aligned), "lag_before_shift": lag, "xcorr_peak": peak, "shift": shift,
             "rms_ratio_db": 20 * np.log10(rms(aligned) / rms(noisy)),
             "speech_rms_ratio_db": 20 * np.log10(rms(aligned[:m][mask]) / rms(noisy[:m][mask])),
             "speech_vs_clean_rms_db": 20 * np.log10(rms(aligned[:m][mask]) / rms(clean[:m][mask])),
             "residual_lag": lag_of(clean, aligned)[0]}
        if v == "js_fp32":
            r["as_trimmed"] = scores(clean, s[:n])
        rec["variants"][v] = r
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="ceva,vbd,vbd_remix")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text())
    RESULTS.mkdir(exist_ok=True)
    for s in a.sets.split(","):
        items = [it for it in manifest if it["set"] == s]
        with Pool(a.workers) as pool:
            recs = []
            for k, r in enumerate(pool.imap(one, items, chunksize=1)):
                recs.append(r)
                if k % 50 == 0:
                    print(f"{s}: {k + 1}/{len(items)}", flush=True)
        (RESULTS / f"quality_{s}.json").write_text(json.dumps(recs, separators=(",", ":")))
        print(f"{s}: wrote {len(recs)}", flush=True)


if __name__ == "__main__":
    main()
