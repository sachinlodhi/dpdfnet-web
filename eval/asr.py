"""Speech recognition on clean / noisy / denoised audio: writes hypotheses, scoring is in report.py.

Engines:
  vosk     Kaldi small English model (vosk-model-small-en-us-0.15), free dictation, no grammar.
  whisper  faster-whisper "small" (CTranslate2, int8 on CPU), language fixed, temperature 0,
           no conditioning on previous text, beam 5, no VAD filter (--vad: with faster-whisper's
           Silero VAD filter, results saved as whisper_vad).
Conditions: clean, noisy, js_fp32, js_qint8 (the JS outputs re-aligned by 480 samples).
Sets: vbd and vbd_remix (English, real transcripts) for both engines; ceva (Spanish/French/
German, no transcripts: the clean reference's Whisper transcript is the pseudo-reference)
for Whisper only.

Writes eval/results/asr_<engine>_<set>.json: [{id, snr, ..., hyp: {condition: text}}].
Re-running resumes from eval/work/asr/<engine>_<set>.jsonl.
--per-band K keeps a stratified, seeded subset (used for Whisper, which pads every short
utterance to a 30 s window and so costs ~5 s per transcription on one core): K files per SNR
band on vbd; K utterances, each at all three SNRs, on vbd_remix; one clip per (SNR, noise
scene) on ceva, the language drawn at random.
Usage: python eval/asr.py --engine vosk --model DIR [--sets vbd,vbd_remix] [--workers 6]
       python eval/asr.py --engine whisper --model DIR [--sets vbd,vbd_remix,ceva] [--workers 6]
"""

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, WORK, RESULTS = HERE / "data", HERE / "work", HERE / "results"
LOOKAHEAD = 480
CONDITIONS = ("clean", "noisy", "js_fp32", "js_qint8")
LANG = {"english": "en", "spanish": "es", "french": "fr", "german": "de"}
SEED = 20261214
ENGINE = None


def audio(it, cond):
    if cond in ("clean", "noisy"):
        x, sr = sf.read(DATA / it[cond], dtype="float32")
        assert sr == 16000
        return x
    y = np.fromfile(WORK / "out" / cond / it["set"] / f"{it['id']}.f32", dtype="<f4")
    return y[LOOKAHEAD:LOOKAHEAD + sf.info(DATA / it["noisy"]).frames]


def init(engine, model_dir, vad=False):
    global ENGINE
    if engine == "vosk":
        import vosk

        vosk.SetLogLevel(-1)
        model = vosk.Model(model_dir)

        def run(x, lang):
            assert lang == "en"
            rec = vosk.KaldiRecognizer(model, 16000)
            pcm = (np.clip(x, -1, 32767 / 32768) * 32768).astype("<i2").tobytes()
            parts = []
            for i in range(0, len(pcm), 8000):  # 250 ms of 16-bit audio per call
                if rec.AcceptWaveform(pcm[i:i + 8000]):
                    parts.append(json.loads(rec.Result()).get("text", ""))
            parts.append(json.loads(rec.FinalResult()).get("text", ""))
            return " ".join(p for p in parts if p)
    else:
        from faster_whisper import WhisperModel

        model = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=1, num_workers=1)

        def run(x, lang):
            segs, _ = model.transcribe(x, language=lang, beam_size=5, temperature=0.0,
                                       condition_on_previous_text=False, vad_filter=vad)
            return " ".join(s.text.strip() for s in segs)
    ENGINE = run


def stratified(items, s, k):
    rng = np.random.default_rng(SEED)
    if s == "vbd_remix":
        utts = sorted({it["utt"] for it in items})
        keep = set(rng.choice(utts, size=k, replace=False))
        return [it for it in items if it["utt"] in keep]
    groups = {}
    for it in items:
        groups.setdefault((it["snr"], it["noise"]) if s == "ceva" else it["snr"], []).append(it["id"])
    keep = set()
    for key in sorted(groups):
        ids = sorted(groups[key])
        keep.update(rng.choice(ids, size=1 if s == "ceva" else min(k, len(ids)), replace=False))
    return [it for it in items if it["id"] in keep]


def one(it):
    lang = LANG[it.get("language", "english")]
    return {**{k: it[k] for k in ("set", "id", "snr", "noise", "language", "utt", "text") if k in it},
            "hyp": {c: ENGINE(audio(it, c), lang) for c in CONDITIONS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=("vosk", "whisper"), required=True)
    ap.add_argument("--model", required=True, help="model directory")
    ap.add_argument("--sets", default="vbd,vbd_remix")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only the first N files per set (smoke test)")
    ap.add_argument("--per-band", type=int, default=0, help="stratified subset (see above); 0 = every file")
    ap.add_argument("--vad", action="store_true", help="Whisper with faster-whisper's Silero VAD filter (results as whisper_vad)")
    a = ap.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text())
    (WORK / "asr").mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    name = a.engine + ("_vad" if a.vad else "")
    for s in a.sets.split(","):
        if a.engine == "vosk" and s == "ceva":
            raise SystemExit("the Vosk model is English-only; the ceva subset is Spanish/French/German")
        log = WORK / "asr" / f"{name}_{s}.jsonl"
        done = {json.loads(line)["id"]: json.loads(line) for line in open(log)} if log.exists() else {}
        items = [it for it in manifest if it["set"] == s][: a.limit or None]
        if a.per_band:
            items = stratified(items, s, a.per_band)
        todo = [it for it in items if it["id"] not in done]
        # longest first, so the pool does not end on one long file
        todo.sort(key=lambda it: -sf.info(DATA / it["noisy"]).frames)
        with open(log, "a") as f, Pool(a.workers, initializer=init, initargs=(a.engine, a.model, a.vad)) as pool:
            for k, r in enumerate(pool.imap_unordered(one, todo)):
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[r["id"]] = r
                if k % 50 == 0:
                    print(f"{name} {s}: {k + 1}/{len(todo)}", flush=True)
        order = [it["id"] for it in items]
        (RESULTS / f"asr_{name}_{s}.json").write_text(json.dumps([done[i] for i in order], separators=(",", ":"), ensure_ascii=False))
        print(f"{name} {s}: wrote {len(order)}", flush=True)


if __name__ == "__main__":
    main()
