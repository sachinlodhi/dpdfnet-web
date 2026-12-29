"""Turn the listening samples into short videos for the README (GitHub plays uploaded video inline, not audio).

Each video is 20 s: the noisy excerpt, then the denoised one, under a spectrogram of both with a moving playhead.
The audio is the committed samples/*.wav, unchanged except for resampling to 48 kHz for AAC.

    python3 scripts/make_sample_videos.py [--out DIR] [scene ...]     (default out: .cache/sample-videos)

Needs numpy, scipy, matplotlib and ffmpeg (with libx264).
"""
import argparse
import json
import subprocess
import wave
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
# Titles from samples/manifest.json, e.g. "English, street noise, 5 dB SNR".
SCENES = {
    m["name"]: f'{m["language"]}, {m["scene"]} noise, {m["snr_db"]} dB SNR'
    for m in json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
}
W, H = 1280, 360  # video size
X0, X1 = 40, 1240  # spectrogram left and right edge, px
Y0, Y1 = 78, 318  # spectrogram top and bottom edge, px
RATE = 16000
BG = "#0e1014"
DB_RANGE = 80  # one colour scale for the whole picture: the loudest bin down to 80 dB below it


def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64) / 32768


def picture(scene, out_png):
    noisy = read_wav(SAMPLES / f"{scene}-noisy.wav")
    denoised = read_wav(SAMPLES / f"{scene}-denoised.wav")
    audio = np.concatenate([noisy, denoised])
    _, _, z = stft(audio, fs=RATE, nperseg=512, noverlap=384)
    db = 20 * np.log10(np.abs(z) + 1e-10)
    top = db.max()

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([X0 / W, 1 - Y1 / H, (X1 - X0) / W, (Y1 - Y0) / H])
    ax.imshow(db, origin="lower", aspect="auto", cmap="magma", vmin=top - DB_RANGE, vmax=top,
              extent=[0, len(audio) / RATE, 0, RATE / 2000], interpolation="bilinear")
    ax.axvline(len(noisy) / RATE, color="white", lw=1.5, alpha=0.9)
    ax.set_axis_off()

    def text(x, y, s, size, color="#e8e8e8", weight="normal", ha="left"):
        fig.text(x / W, 1 - y / H, s, fontsize=size, color=color, fontweight=weight, ha=ha, va="center")

    mid = (X0 + X1) / 2
    text(X0, 24, SCENES[scene], 13, weight="bold")
    text(X1, 24, "sound on", 11, color="#9aa0a6", ha="right")
    text(X0, 58, "BEFORE  noisy", 12, color="#ffb37a", weight="bold")
    text(mid + 12, 58, "AFTER  dpdfnet-web", 12, color="#7ee0a8", weight="bold")
    text(X0, 340, "spectrogram, 0 to 8 kHz", 10, color="#80868b")
    text(X1, 340, "github.com/sachinlodhi/dpdfnet-web", 10, color="#80868b", ha="right")
    fig.savefig(out_png, dpi=100, facecolor=BG)
    plt.close(fig)
    return len(audio) / RATE


def video(scene, out_dir):
    png = out_dir / f"{scene}.png"
    seconds = picture(scene, png)
    mp4 = out_dir / f"{scene}.mp4"
    playhead = f"overlay=x='{X0}+{X1 - X0}*t/{seconds}':y={Y0}"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y",
        "-loop", "1", "-framerate", "30", "-i", str(png),
        "-i", str(SAMPLES / f"{scene}-noisy.wav"),
        "-i", str(SAMPLES / f"{scene}-denoised.wav"),
        "-filter_complex",
        f"[1:a][2:a]concat=n=2:v=0:a=1,aresample=48000[a];"
        f"color=c=white:s=2x{Y1 - Y0}:r=30[ph];[0:v][ph]{playhead},format=yuv420p[v]",
        "-map", "[v]", "-map", "[a]", "-t", f"{seconds}",
        "-c:v", "libx264", "-crf", "24", "-preset", "slow",
        "-c:a", "aac", "-b:a", "160k", "-ac", "1",
        "-movflags", "+faststart", "-map_metadata", "-1", "-fflags", "+bitexact",
        str(mp4),
    ], check=True)
    return mp4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / ".cache" / "sample-videos"))
    ap.add_argument("scenes", nargs="*", default=list(SCENES))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for scene in args.scenes:
        mp4 = video(scene, out)
        print(f"{mp4} {mp4.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
