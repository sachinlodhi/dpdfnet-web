"""Export the DPDFNet streaming models for dpdfnet-web, plus a parity fixture.

Writes, under --out (default: this repository):
  models/dpdfnet_bt_fp32.onnx        streaming model, any chunk length (a multiple of 10 ms)
  models/dpdfnet_bt_t10_qint8.onnx   same, 8-bit weights, chunks of exactly 100 ms
  models/dpdfnet.json                what JavaScript needs besides the model (onnxruntime-web
                                     cannot read ONNX custom metadata), with each file's sha256
  fixtures/in.f32, fixtures/out_fp32.f32, fixtures/out_qint8.f32
                                     the parity fixture test/dpdfnetCore.test.mjs compares the
                                     port against: fast-dpdfnet's own output, 100 ms chunks,
                                     16 kHz float32 little-endian
The upstream checkpoint is cached in ./.cache.

Needs Python 3.10+ with fast-dpdfnet and its export extras (torch, onnx, onnxscript):
    python3 -m venv .venv
    .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    .venv/bin/pip install "fast-dpdfnet[convert] @ git+https://github.com/suyash-singh101/fast-dpdfnet@87b4d587038bf1c64cc5473da5c1af39cd970329"
    .venv/bin/python scripts/export_model.py --fixture-wav noisy.wav

--fixture-wav (16 kHz, 16-bit) becomes the parity fixture; without it a synthetic signal is used.
The repository's fixture is fast-dpdfnet's docs/audio/scenario1_voices_1_noisy.wav.

The weights are Ceva's DPDFNet baseline (Apache-2.0), as re-exported in the sherpa-onnx release
(Apache-2.0); fast-dpdfnet (Apache-2.0) rebuilds them as a chunked streaming graph. The download
is pinned by its sha256.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
import wave
from pathlib import Path

import numpy as np

try:
    from fast_dpdfnet import FastDPDFNet
    from fast_dpdfnet.batched_export import export_batched_baseline
except ImportError:
    sys.exit(__doc__[__doc__.index("Needs Python"):__doc__.index("--fixture-wav (")].rstrip())

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "dpdfnet_baseline.onnx"
CHUNK = 1600  # 100 ms at 16 kHz, the chunk the browser worker feeds
# Ceva's checkpoint as re-exported for sherpa-onnx: the streaming-state layout fast-dpdfnet
# converts from (Ceva's own Hugging Face file is a different export).
UPSTREAM = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet_baseline.onnx"
UPSTREAM_SHA256 = "debaf0e8893479fca91b8b4c1eae8db195aa8980ccc9012f5809fde2b738151a"
SOURCE = ("Ceva DPDFNet baseline (Apache-2.0), sherpa-onnx speech-enhancement-models/dpdfnet_baseline.onnx, "
          "via fast-dpdfnet 87b4d58 (Apache-2.0)")


def upstream_model():
    if not CACHE.is_file():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(UPSTREAM, timeout=120) as r:
            CACHE.write_bytes(r.read())
    if hashlib.sha256(CACHE.read_bytes()).hexdigest() != UPSTREAM_SHA256:
        CACHE.unlink()
        sys.exit("upstream model checksum mismatch")
    return CACHE


def read_wav_16k(path):
    with wave.open(str(path)) as w:
        if w.getframerate() != 16000 or w.getsampwidth() != 2:
            sys.exit(f"{path}: need a 16 kHz 16-bit wav")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, w.getnchannels())[:, 0]
    return x.astype(np.float32) / 32768.0


def synthetic_noisy(seconds=4.0, seed=7):
    """Voiced-like harmonics with a syllable envelope, plus pink-ish noise and a hum."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * 16000)) / 16000
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / 16000
    voice = sum(np.sin(k * phase) / k for k in range(1, 12))
    voice *= np.clip(np.sin(2 * np.pi * 2.5 * t), 0, None) ** 2
    noise = np.cumsum(rng.standard_normal(len(t))) * 0.002
    noise -= np.convolve(noise, np.ones(400) / 400, mode="same")
    return (0.15 * voice / np.abs(voice).max() + noise + 0.02 * np.sin(2 * np.pi * 60 * t)).astype(np.float32)


def model_json(engine, path):
    sess = engine.sess
    return {
        "format": "seq_bt_v1",
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "fixedT": engine.fixed_t,
        "inputs": {i.name: i.shape for i in sess.get_inputs()},
        "outputs": [o.name for o in sess.get_outputs()],
    }


def main():
    ap = argparse.ArgumentParser(description="Export the DPDFNet streaming models and a parity fixture.")
    ap.add_argument("--out", type=Path, default=ROOT, help="write models/ and fixtures/ under this folder (default: the repository)")
    ap.add_argument("--fixture-wav", type=Path, help="16 kHz 16-bit wav for the parity fixture (default: a synthetic signal)")
    args = ap.parse_args()
    models, fixtures = args.out / "models", args.out / "fixtures"
    models.mkdir(parents=True, exist_ok=True)
    fixtures.mkdir(parents=True, exist_ok=True)

    src = upstream_model()
    fp32 = export_batched_baseline(src, models / "dpdfnet_bt_fp32.onnx")
    q8 = export_batched_baseline(src, models / "dpdfnet_bt_t10_qint8.onnx", fixed_t_qint8=10)

    e32, e8 = FastDPDFNet(fp32), FastDPDFNet(q8)
    info = {
        "source": SOURCE,
        "sampleRate": 16000, "hop": 160, "nFft": 320,
        "erbInit": e32.erb_init.tolist(),
        "specInit": e32.spec_init.tolist(),
        "erbFb": e32.erb_fb.reshape(-1).tolist(),  # [161, 32] row-major
        "models": {"fp32": model_json(e32, fp32), "qint8": model_json(e8, q8)},
    }
    (models / "dpdfnet.json").write_text(json.dumps(info))

    x = read_wav_16k(args.fixture_wav) if args.fixture_wav else synthetic_noisy()
    x = x[: len(x) // CHUNK * CHUNK]
    for name, engine in (("fp32", e32), ("qint8", e8)):
        state = engine.create_stream()
        y = np.concatenate([engine.process_chunk(x[i:i + CHUNK], state) for i in range(0, len(x), CHUNK)])
        y.astype("<f4").tofile(fixtures / f"out_{name}.f32")
    x.astype("<f4").tofile(fixtures / "in.f32")
    for name in ("fp32", "qint8"):
        print(f"{info['models'][name]['file']}  sha256 {info['models'][name]['sha256']}")
    print(f"models in {models}, fixture ({len(x) / 16000:.1f} s) in {fixtures}")


if __name__ == "__main__":
    main()
