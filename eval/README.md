# eval/: output quality and speech-recognition effect

This folder answers two questions:

1. Is the JavaScript port's output the same as the Python original's?
2. Does denoising help or hurt speech recognition?

The results are in [RESULTS.md](RESULTS.md), raw per-file numbers in `results/*.json`, and the data in [DATA.md](DATA.md).

The only part of the package used here is `src/dpdfnetCore.js`, through its stable API.

## What each script does

| script | runtime | does |
|---|---|---|
| `fetch_data.py` | metrics env | downloads and prepares `data/` and writes `data/manifest.json` |
| `js_denoise.mjs` | Node 22, `onnxruntime-web` 1.31.1 (WASM, 1 thread) | denoises every file with the JS port, streaming in 100 ms chunks → `work/out/js_{fp32,qint8}/` |
| `py_reference.py` | reference env (fast-dpdfnet) | writes fast-dpdfnet `enhance()` outputs to `work/out/py_enh_*/`, plus per-file JS-vs-Python agreement (same streaming protocol, and vs `enhance()`) |
| `metrics.py` | metrics env | per-file scores against the clean reference: PESQ-WB, STOI, ESTOI, SI-SNR, lag, and level → `results/quality_<set>.json` |
| `asr.py` | metrics env | Vosk small en-US and Whisper small transcripts of clean / noisy / JS fp32 / JS qint8 → `results/asr_<engine>_<set>.json` |
| `warm_start.py` | metrics env | cold vs warm denoiser start on VoiceBank+DEMAND: quality by segment and Vosk errors by word position → `results/warm_start_vbd.json` |
| `onset_level.py` | metrics env | output/clean level in the quiet lead-in, the first 150 ms of speech and later speech (cold and warm) → `results/onset_level_vbd.json` |
| `report.py` | metrics env | builds the tables (`results/tables.md`, `results/summary.json`) and merges agreement into `results/agreement.json` |

## Re-run everything

Run these from the repository root. You need:
- the exported models in `models/` (see `scripts/export_model.py`);
- about 7 GB of free disk at the peak (1.1 GB data, 0.6 GB ASR models, 4.5 GB of float32 outputs in `work/out/`, plus the two Python environments);
- about 1.5 h on 6 cores. The Whisper step is run on a stratified subset (`--per-band 30`). Whisper pads every 2–3 s utterance to a 30 s window, so the full 13k transcriptions would take many hours.

```bash
# environments
uv venv -p 3.12 .venv-eval && VIRTUAL_ENV=.venv-eval uv pip install --exclude-newer 2026-11-30 -r eval/requirements.txt
uv venv -p 3.10 .venv-ref  && VIRTUAL_ENV=.venv-ref  uv pip install --exclude-newer 2026-11-30 -r eval/requirements-reference.txt
(cd eval && npm ci)

# data (~1.2 GB downloaded, 1.1 GB kept) and ASR models; see DATA.md
.venv-eval/bin/python eval/fetch_data.py
# Vosk small en-US 0.15 -> eval/work/models/vosk-model-small-en-us-0.15 ; faster-whisper small -> eval/work/models/faster-whisper-small (DATA.md)

# 1. denoise with the JS port (6 processes)
for i in 0 1 2 3 4 5; do node eval/js_denoise.mjs --shard $i/6 & done; wait
# 2. Python reference + agreement (needs step 1)
for i in 0 1 2 3 4 5; do OMP_NUM_THREADS=1 .venv-ref/bin/python eval/py_reference.py --shard $i/6 & done; wait
# 3. quality metrics
.venv-eval/bin/python eval/metrics.py --workers 6
# 4. speech recognition
.venv-eval/bin/python eval/asr.py --engine vosk --model eval/work/models/vosk-model-small-en-us-0.15 --sets vbd,vbd_remix --workers 6
.venv-eval/bin/python eval/asr.py --engine whisper --model eval/work/models/faster-whisper-small --sets vbd,vbd_remix,ceva --per-band 30 --workers 6
.venv-eval/bin/python eval/asr.py --engine whisper --vad --model eval/work/models/faster-whisper-small --sets ceva --per-band 30 --workers 6
# 4b. cold vs warm start (VoiceBank+DEMAND, JS fp32, Vosk)
node eval/js_denoise.mjs --sets vbd --variants fp32 --warmup 2
.venv-eval/bin/python eval/warm_start.py --vosk-model eval/work/models/vosk-model-small-en-us-0.15
.venv-eval/bin/python eval/onset_level.py
# 5. tables
.venv-eval/bin/python eval/report.py
```

Each process uses one thread (`OMP_NUM_THREADS=1`, Whisper `cpu_threads=1`, onnxruntime-web `numThreads=1`).

Steps 1, 2 and 4 resume where they stopped. Once step 3 has run, `work/out/py_enh_*` can be deleted. Once step 4b has run, so can the rest of `work/`. (This run's `work/` has been deleted.)

`report.py` needs only `results/` and `data/whisper_english_spelling.json`.

## Alignment

The JS stream (as run here) and fast-dpdfnet's `enhance()` both drop the first 320 samples (20 ms). Cross-correlation against the clean reference shows the output still lags the input by 480 more samples (30 ms), so the end-to-end delay is 800 samples (50 ms): 10 ms of STFT and overlap-add and 40 ms inside the model (REPORT.md).

`metrics.py` scores every output after shifting it by those 480 samples, and it checks the shift for every file. The per-file lag before and after the shift is in `results/quality_*.json`. For JS fp32 it also scores the unshifted output, which shows what the offset costs.

Ceva's own published outputs need no shift.
