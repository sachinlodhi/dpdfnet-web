"""Python reference outputs (fast-dpdfnet) and JS-vs-Python agreement, per file.

Runs in a Python that has fast-dpdfnet installed (numpy, scipy, onnxruntime; see README.md).
For every file in eval/data/manifest.json:
  - py_enh_<v>:    fast-dpdfnet's offline FastDPDFNet.enhance() (what a Python user runs),
                   saved to eval/work/out/py_enh_<v>/<set>/<id>.f32 for the quality metrics;
  - py_stream_<v>: process_chunk() in 100 ms chunks from a fresh stream, end padded with
                   silence, 320 samples trimmed, N + 480 samples kept: the exact protocol of js_denoise.mjs,
                   so JS-vs-Python differences are the port alone (kept in memory only).
Then compares the JS outputs (run js_denoise.mjs first) with both.
Writes eval/work/agree/<set>_<shard>.jsonl.
Usage: python eval/py_reference.py [--sets ceva,vbd,vbd_remix] [--shard i/n] [--models dir]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from fast_dpdfnet import FastDPDFNet

HERE = Path(__file__).resolve().parent
CHUNK, DELAY, LOOKAHEAD = 1600, 320, 480
FILES = {"fp32": "dpdfnet_bt_fp32.onnx", "qint8": "dpdfnet_bt_t10_qint8.onnx"}


def read_wav(path):
    rate, x = wavfile.read(path)
    assert rate == 16000, (path, rate)
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648
    x = x.astype(np.float32)
    return x.mean(axis=1).astype(np.float32) if x.ndim > 1 else x


def stream(engine, x):
    total = -(-(len(x) + DELAY + LOOKAHEAD) // CHUNK) * CHUNK
    padded = np.zeros(total, np.float32)
    padded[: len(x)] = x
    st = engine.create_stream()
    y = np.concatenate([engine.process_chunk(padded[i:i + CHUNK], st) for i in range(0, total, CHUNK)])
    return y[DELAY:DELAY + len(x) + LOOKAHEAD]


def agree(got, want, skip=0):
    d = got[skip:].astype(np.float64) - want[skip:].astype(np.float64)
    err = float(np.sum(d * d))
    sig = float(np.sum(want[skip:].astype(np.float64) ** 2))
    return {"max_abs": float(np.max(np.abs(d))), "snr_db": float(10 * np.log10(sig / max(err, 1e-30)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="ceva,vbd,vbd_remix")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--models", default=str(HERE.parent / "models"))
    a = ap.parse_args()
    shard, shards = map(int, a.shard.split("/"))
    data, work = HERE / "data", HERE / "work"
    manifest = json.loads((data / "manifest.json").read_text())
    engines = {v: FastDPDFNet(Path(a.models) / f) for v, f in FILES.items()}
    (work / "agree").mkdir(parents=True, exist_ok=True)
    for s in a.sets.split(","):
        items = [it for it in manifest if it["set"] == s]
        with open(work / "agree" / f"{s}_{shard}.jsonl", "w") as out:
            run(engines, data, work, [it for i, it in enumerate(items) if i % shards == shard], out, f"{s} {shard}/{shards}")


def run(engines, data, work, mine, out, tag):
    for k, it in enumerate(mine):
        x = read_wav(data / it["noisy"])
        rec = {"set": it["set"], "id": it["id"], "n": len(x)}
        streams = {}
        for v, eng in engines.items():
            enh = eng.enhance(x)
            p = work / "out" / f"py_enh_{v}" / it["set"] / f"{it['id']}.f32"
            p.parent.mkdir(parents=True, exist_ok=True)
            enh.astype("<f4").tofile(p)
            streams[v] = stream(eng, x)
            js = np.fromfile(work / "out" / f"js_{v}" / it["set"] / f"{it['id']}.f32", dtype="<f4")
            assert len(js) == len(x) + LOOKAHEAD, (it["id"], len(js), len(x))
            rec[f"{v}_js_vs_py_stream"] = agree(js, streams[v])
            # enhance() returns N samples with the same 320 trim: compare the first N
            rec[f"{v}_js_vs_py_enhance"] = agree(js[:len(x)], enh)
            rec[f"{v}_js_vs_py_enhance_after_1s"] = agree(js[:len(x)], enh, skip=16000)
            rec[f"{v}_py_stream_vs_py_enhance"] = agree(streams[v][:len(x)], enh)
        rec["qint8_vs_fp32_py_stream"] = agree(streams["qint8"], streams["fp32"])
        out.write(json.dumps(rec) + "\n")
        out.flush()
        if k % 25 == 0:
            print(f"{tag}: {k + 1}/{len(mine)}", flush=True)
    print(f"{tag} done", flush=True)


if __name__ == "__main__":
    main()
