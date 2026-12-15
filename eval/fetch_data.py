"""Download and prepare the evaluation data into eval/data/ (git-ignored). See eval/DATA.md.

  1. ceva/       a subset of Ceva-IP/DPDFNet_EvalSet (Apache-2.0): 3 languages x 9 noise
                 scenes x SNR 0/5/10 dB = 81 noisy/clean pairs (~2.2 min each, 16 kHz),
                 plus Ceva's own DPDFNet "Baseline" outputs for the Spanish clips.
  2. vbd/        the VoiceBank+DEMAND test set (CC BY 4.0): 824 utterances with transcripts,
                 resampled 48 kHz -> 16 kHz mono, native SNR 2.5/7.5/12.5/17.5 dB.
  3. vbd_remix/  the same utterances re-mixed at 0/5/10 dB with their own DEMAND noise
                 (noise = noisy - clean), so the speech recogniser sees low SNRs too.
  4. whisper_english_spelling.json  Whisper's British->American spelling map (MIT), used by
                 report.py to normalise transcripts.

Writes eval/data/manifest.json. Re-running skips files that are already there.
Usage: python eval/fetch_data.py [--remix N]    (N utterances re-mixed, default all 824)
"""

import argparse
import csv
import io
import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CEVA_REPO = "Ceva-IP/DPDFNet_EvalSet"
CEVA_REV = "24866d8ae065f0518aef0f5f0c6200f31166af98"  # pinned commit (2026-01-22)
CEVA_LANGS = ("spanish", "french", "german")
CEVA_BASELINE_LANGS = ("spanish",)
VBD = "https://datashare.ed.ac.uk/bitstream/handle/10283/2791/"
REMIX_SNRS = (0, 5, 10)
# British -> American spelling map used by Whisper's English text normaliser (MIT, OpenAI)
SPELLING = "https://raw.githubusercontent.com/openai/whisper/v20240930/whisper/normalizers/english.json"
SEED = 20261214


def fetch(url, dest, tries=4):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "dpdfnet-web-eval"})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.rename(dest)
            return dest
        except Exception as e:  # network hiccups: retry with backoff
            print(f"  retry {i + 1} {url}: {e}")
            time.sleep(5 * (i + 1))
    raise SystemExit(f"download failed: {url}")


def ceva():
    meta = fetch(f"https://huggingface.co/datasets/{CEVA_REPO}/resolve/{CEVA_REV}/metadata.csv", DATA / "ceva" / "metadata.csv")
    rows = [r for r in csv.DictReader(open(meta)) if r["model_name"] == "Noisy" and r["language"] in CEVA_LANGS]
    items = []
    for r in sorted(rows, key=lambda r: r["utt_id"]):
        base = Path(r["file_name"]).name.removesuffix("_noisy.wav")
        parts = {"noisy": f"Noisy/{base}_noisy.wav", "clean": f"Clean/{base}_clean.wav"}
        if r["language"] in CEVA_BASELINE_LANGS:
            parts["ceva_baseline"] = f"Baseline/{base}_baseline.wav"
        paths = {}
        for k, rel in parts.items():
            dest = DATA / "ceva" / rel
            fetch(f"https://huggingface.co/datasets/{CEVA_REPO}/resolve/{CEVA_REV}/{rel}", dest)
            paths[k] = str(dest.relative_to(DATA))
        items.append({"set": "ceva", "id": base, "language": r["language"], "noise": r["noise_type"],
                      "snr": float(r["snr_db"]), **paths})
        print(f"  ceva {len(items)}/{len(rows)}", end="\r")
    print()
    return items


def to16k(data, sr):
    x = data.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr == 16000:
        return x.astype(np.float32)
    assert sr == 48000, sr
    return resample_poly(x, 1, 3).astype(np.float32)


def vbd():
    dl = DATA / "_download"
    out = DATA / "vbd"
    zips = {k: fetch(VBD + f"{k}.zip", dl / f"{k}.zip") for k in ("clean_testset_wav", "noisy_testset_wav", "testset_txt", "logfiles")}
    with zipfile.ZipFile(zips["logfiles"]) as z:
        name = next(n for n in z.namelist() if n.endswith("log_testset.txt"))
        log = {}
        for line in z.read(name).decode().split("\n"):
            p = line.split()
            if len(p) >= 3:
                log[p[0]] = (p[1], float(p[2]))
    with zipfile.ZipFile(zips["testset_txt"]) as z:
        txt = {Path(n).stem: z.read(n).decode("utf-8", "replace").strip() for n in z.namelist() if n.endswith(".txt")}
    for kind in ("clean", "noisy"):
        (out / kind).mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zips[f"{kind}_testset_wav"]) as z:
            for n in z.namelist():
                if not n.endswith(".wav"):
                    continue
                dest = out / kind / Path(n).name
                if dest.exists():
                    continue
                x, sr = sf.read(io.BytesIO(z.read(n)))
                sf.write(dest, np.clip(to16k(x, sr), -1, 32767 / 32768), 16000, subtype="PCM_16")
    items = []
    for f in sorted((out / "clean").glob("*.wav")):
        uid = f.stem
        noise, snr = log[uid]
        items.append({"set": "vbd", "id": uid, "noise": noise, "snr": snr, "text": txt[uid],
                      "noisy": f"vbd/noisy/{uid}.wav", "clean": f"vbd/clean/{uid}.wav"})
    return items


def remix(vbd_items, n):
    """noise = noisy - clean (the mixture is additive), rescaled to 0/5/10 dB by energy ratio."""
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(vbd_items), size=min(n, len(vbd_items)), replace=False))
    out = DATA / "vbd_remix"
    out.mkdir(parents=True, exist_ok=True)
    items, residual = [], []
    for i in pick:
        it = vbd_items[i]
        c, _ = sf.read(DATA / it["clean"], dtype="float32")
        y, _ = sf.read(DATA / it["noisy"], dtype="float32")
        noise = (y - c).astype(np.float64)
        pc, pn = np.mean(c.astype(np.float64) ** 2), np.mean(noise ** 2)
        residual.append(10 * np.log10(pc / pn))
        for snr in REMIX_SNRS:
            mix = c + noise * np.sqrt(pc / (pn * 10 ** (snr / 10)))
            gain = min(1.0, 0.99 / np.abs(mix).max())  # metrics are scale-invariant; ASR level is noted
            dest = out / f"{it['id']}_snr{snr}.wav"
            if not dest.exists():
                sf.write(dest, (mix * gain).astype(np.float32), 16000, subtype="PCM_16")
            items.append({"set": "vbd_remix", "id": f"{it['id']}_snr{snr}", "utt": it["id"], "noise": it["noise"],
                          "snr": float(snr), "text": it["text"], "ref_gain": gain,
                          "noisy": str(dest.relative_to(DATA)), "clean": it["clean"]})
    return items, residual


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remix", type=int, default=824)
    ap.add_argument("--keep-download", action="store_true")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    fetch(SPELLING, DATA / "whisper_english_spelling.json")
    items = ceva()
    v = vbd()
    r, residual = remix(v, a.remix)
    native = np.array([it["snr"] for it in v])
    print(f"ceva {len(items)}, vbd {len(v)}, remix {len(r)}; vbd log SNR mean {native.mean():.2f} dB, "
          f"energy SNR of (noisy - clean) on remixed utts mean {np.mean(residual):.2f} dB")
    (DATA / "manifest.json").write_text(json.dumps(items + v + r, indent=0))
    if not a.keep_download:
        shutil.rmtree(DATA / "_download", ignore_errors=True)


if __name__ == "__main__":
    main()
