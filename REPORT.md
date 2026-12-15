# dpdfnet-web: measurements and findings

This report covers dpdfnet-web 0.1.0, a JavaScript port of the streaming DPDFNet speech denoiser from
[fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet). It runs on onnxruntime-web (WebAssembly)
in the browser and in Node. Everything was measured on 2026-12-14. The raw data is in `bench/results/*.json`
and `eval/results/*.json`, and the scripts that produced it are in `bench/` and `eval/`. Where the two
`RESULTS.md` files and the JSON disagree, this report uses the JSON; the disagreements are listed in
[section 7.8](#78-where-the-earlier-write-ups-and-the-json-disagree).

## Contents

1. [Summary](#1-summary)
2. [Method](#2-method)
3. [Parity with the Python original and with Ceva's output](#3-parity-with-the-python-original-and-with-cevas-output)
4. [Performance](#4-performance)
5. [Quality](#5-quality)
6. [Speech recognition](#6-speech-recognition)
7. [Findings and caveats](#7-findings-and-caveats)
8. [How to reproduce](#8-how-to-reproduce)
9. [Credits and licences](#9-credits-and-licences)

## 1. Summary

- **What it is.** dpdfnet-web is fast-dpdfnet's streaming runtime for Ceva's DPDFNet baseline model, ported to
  JavaScript. It takes 16 kHz mono audio and cleans it in 10 ms frames, in a Web Worker or in Node, on
  onnxruntime-web 1.31.1 (WebAssembly, CPU, 1 thread). It uses two exports of the same checkpoint:
  - an 8-bit model (`qint8`): the default, in the npm package, fixed 100 ms chunks;
  - a full-precision model (`fp32`): a Release asset or rebuilt by the export script, any multiple of 10 ms.
- **It matches the Python original and Ceva's published output.**
  - **fp32:** over 3,377 evaluation files, under the same streaming protocol, it matches fast-dpdfnet in
    Python with a largest difference of 6.9e-6, at least 110 dB SNR (median 134 dB).
  - **qint8:** at least 49 dB (median 68 dB). The 8-bit model is itself about 53 dB from fp32.
  - **Ceva's published output:** on the 27 clips where Ceva publishes output from the same model, the port
    scores PESQ-WB 3.17 against Ceva's 3.16, with identical STOI, ESTOI and SI-SNR.
- **Speed and cost.** Measured on an AMD Ryzen AI 9 HX 370 laptop with 1 thread and 100 ms chunks.
  - **fp32:** 5.0 ms per 100 ms of audio in Chrome (5.3 ms in Node), about 5% of one core.
  - **qint8 (the packaged default):** 6.0 ms in Chrome (7.4 ms in Node), about 6 to 7%.
  - **More threads:** no consistent gain.
  - **Creating a session:** 0.26 s (fp32) or 0.54 s (qint8) in Chrome, cold, not counting the download.
- **Size.**
  - **Runtime:** the onnxruntime-web `.wasm` is 14.8 MB (3.8 MB gzip, 2.4 MB brotli).
  - **Models:** qint8 is 3.1 MB (2.4 MB gzip); fp32 is 8.7 MB (8.0 MB gzip).
  - **First visit:** about 6.3 MB gzip in total with qint8, and 11.8 MB with fp32.
  - **Memory:** the WebAssembly heap is 23 MB (qint8) or 33 MB (fp32). For fp32 it did not grow over 460
    chunks.
- **Delay.**
  - **Stream delay:** the output lags the input by 800 samples (50 ms). 10 ms is the STFT and
    overlap-add; the other 40 ms (4 frames) is inside the model.
  - **Live microphone:** with 100 ms chunks, the total added delay is about 155 ms.
  - **Finding for fast-dpdfnet:** its `enhance()` compensates only 320 samples, so its output is 480 samples
    (30 ms) late; see [7.1](#71-the-delay-is-800-samples-enhance-compensates-320).
- **Quality gains are large.** On 81 noisy clips from Ceva's evaluation set (0 to 10 dB SNR), denoising
  raises PESQ-WB from 1.31 to 3.06, STOI from 0.828 to 0.912 and SI-SNR from 0.3 to 13.3 dB. On the
  VoiceBank+DEMAND test set, PESQ-WB rises from 1.97 to 2.55, but STOI falls slightly (0.921 to 0.917),
  because it falls on the cleaner files.
- **Speech recognition: mostly no gain.** This answers the question in fast-dpdfnet issue #5 for this model.
  - **Vosk small:** denoising helps only in heavy noise (−2.3 WER points at 0 dB) and costs 1 to 2 points on
    cleaner audio.
  - **Whisper small:** no significant benefit in any SNR band, and it leans worse (+1.3 to +1.4 points on
    English, with intervals that include zero).
- **Recommendation.**
  - **Use it for audio people listen to:** calls, recordings, playback.
  - **Before Whisper-class ASR:** send the original audio instead.
  - **Before a small Kaldi-class recogniser:** use it only when the input is known to be very noisy
    (about 2.5 dB SNR or worse).
  - **Which model:** keep qint8 for the smaller download; use fp32 for lower CPU, faster start and chunks
    shorter than 100 ms.
  - **Alignment:** anything that aligns the output with other signals should use 800 samples.

## 2. Method

### 2.1 What was compared

| system | what it is |
|---|---|
| **JS fp32 / JS qint8** | `src/dpdfnetCore.js` on onnxruntime-web 1.31.1 (WebAssembly, 1 thread). In the evaluation, each file is one fresh stream fed in 100 ms chunks (Node 22). |
| **Python fp32 / Python qint8** | fast-dpdfnet at commit 87b4d58 on onnxruntime 1.23.2. Quality scores use `FastDPDFNet.enhance()`. The per-file agreement in [3.1](#31-the-port-against-fast-dpdfnet-per-file) also uses `process_chunk` with the same streaming protocol as the port. |
| **Ceva's published output** | Ceva's own DPDFNet-baseline outputs, published with the evaluation set. They are available for the 27 Spanish clips. |
| **Noisy** | the unprocessed input |
| **Clean** | the clean recording, used as the reference, and as the floor for speech recognition |

### 2.2 Versions

| component | version |
|---|---|
| dpdfnet-web | 0.1.0 (this repository) |
| fast-dpdfnet | commit `87b4d587038bf1c64cc5473da5c1af39cd970329` |
| checkpoint | sherpa-onnx release asset `speech-enhancement-models/dpdfnet_baseline.onnx`, sha256 `debaf0e8…151a` |
| exported models | `dpdfnet_bt_fp32.onnx` sha256 `a8011d2b…`; `dpdfnet_bt_t10_qint8.onnx` sha256 `3afb0f4c…` (full hashes in `models/dpdfnet.json`) |
| export environment | Python 3.10.20, torch 2.14.1+cpu, onnx 1.23.2, onnxruntime 1.23.2, onnxscript 0.7.2, numpy 2.2.6 |
| JS runtime | onnxruntime-web 1.31.1, `ort-wasm-simd-threaded.wasm`, `graphOptimizationLevel: 'all'` |
| Node | v22.22.1 |
| Chrome | 158.0.8127.36, headless, `channel: 'chrome'`, fresh temporary profile per launch, driven by playwright-core 1.65.1 |
| Python reference environment | Python 3.10, numpy 2.2.6, scipy 1.15.3, onnxruntime 1.23.2, fast-dpdfnet at 87b4d58 |
| metrics and ASR environment | Python 3.12; pesq 0.0.4, pystoi 0.4.1, jiwer 4.0.0, num2words 0.5.14, numpy 2.5.5, scipy 1.18.1, vosk 0.3.45, faster-whisper 1.2.1, CTranslate2 4.9.1 (full freeze in `eval/requirements.txt`, resolved with `--exclude-newer 2026-11-30`) |
| ASR models | Vosk `vosk-model-small-en-us-0.15`; faster-whisper small (`Systran/faster-whisper-small` @ `536b0662`, run as int8) |

### 2.3 Machine

| | |
|---|---|
| CPU | AMD Ryzen AI 9 HX 370 w/ Radeon 890M, 24 logical cores (a laptop part) |
| RAM, OS | 29.9 GB, Linux 7.0.0-48-generic (Ubuntu 26.04) |
| Load | The machine was shared and other jobs were running. The load average was 5 to 16 on 24 threads during the benchmarks, so timings are given with ranges. |

The evaluation ran on the same machine, on CPU only, with one thread per process.

### 2.4 Data

| set | source | licence | content | size | used for |
|---|---|---|---|---|---|
| **Ceva subset** | [`Ceva-IP/DPDFNet_EvalSet`](https://huggingface.co/datasets/Ceva-IP/DPDFNet_EvalSet) @ `24866d8a` | Apache-2.0 | 81 clips: Spanish, French and German × 9 noise scenes × SNR 0/5/10 dB. Each clip is 112–139 s; 2.79 h in total. Ceva's baseline output is included for the 27 Spanish clips. There is no English and there are no transcripts. | ~750 MB | quality; Whisper (27 clips) |
| **VoiceBank+DEMAND test set** | Valentini-Botinhao, University of Edinburgh, 2017, [doi:10.7488/ds/2117](https://doi.org/10.7488/ds/2117) | CC BY 4.0 | 824 English utterances (2–3 s each) from 2 speakers, at SNR 2.5/7.5/12.5/17.5 dB, with DEMAND noises. Resampled from 48 to 16 kHz. Comes with transcripts. | ~470 MB downloaded | quality; Vosk; Whisper (subset) |
| **Re-mix** | derived from the VoiceBank+DEMAND test set: each file's own noise (`noisy − clean`) rescaled to 0/5/10 dB energy ratio | CC BY 4.0 | 2,472 files (824 × 3), same transcripts | (generated) | quality; Vosk; Whisper (subset) |
| **Spelling map** | `whisper/normalizers/english.json`, openai/whisper `v20240930` | MIT | British to American spelling, applied to reference and hypothesis alike | small | text normalisation |

- **Size on disk.** The prepared data is about 1.1 GB. None of it is committed, and `eval/fetch_data.py`
  rebuilds it.
- **Files.** Quality was scored on 81 + 824 + 2,472 = 3,377 files.
- **SNR labels.** They differ between the sets:
  - Ceva's labels are its own definition, and the clips contain speech-free stretches.
  - VoiceBank+DEMAND's labels are about 1.5 dB above the plain energy ratio.
  - The re-mix uses the plain energy ratio.

### 2.5 Alignment protocol

fast-dpdfnet's `enhance()` drops the first 320 samples (20 ms) of its output, and the evaluation's
`js_denoise.mjs` trimmed the JS stream the same way so that the two line up. That is less than the total delay
of 800 samples ([4.7](#47-delay-and-latency-budget)). The package's own Node helper removes all 800.

- **Every output was checked.** `eval/metrics.py` cross-correlates each output with the clean reference
  over ±2000 samples.
- **All 3,377 files lag by 480 more samples.** This holds for JS and Python, fp32 and qint8 alike.
- **Scoring.** Every system is scored after removing 800 samples in total. Python `enhance()` then comes up
  480 samples short, so its tail is zero-filled.
- **Ceva's files** are scored as published: their lag is 0.
- **The cost of misalignment.** For JS fp32, `metrics.py` also scores the output with only the 320-sample
  trim ([7.1](#71-the-delay-is-800-samples-enhance-compensates-320)).

### 2.6 Metrics and statistics

- **Quality:**
  - PESQ wideband (P.862.2);
  - STOI and extended STOI (ESTOI);
  - scale-invariant SNR (SI-SNR).

  All are computed against the clean recording at 16 kHz. Tables show means over files.
- **Speech recognition:** word error rate (WER) from `jiwer`, pooled over the files in a row.
  - **English normalisation:** lowercase; Whisper's spelling map; numbers spelled out with `num2words`;
    punctuation removed.
  - **Other languages:** casefolded, with punctuation removed.
- **Intervals:** Δ is the denoised WER minus the noisy WER, in points. The 95% intervals come from a paired
  bootstrap over files (2,000 draws).
- **Files better / worse:** files where JS fp32 made fewer or more errors than the noisy input.
- **Recogniser settings:**
  - **Vosk:** free dictation with no grammar.
  - **Whisper:** language fixed, beam 5, temperature 0, no conditioning on previous text, and no VAD
    unless stated.

## 3. Parity with the Python original and with Ceva's output

### 3.1 The port against fast-dpdfnet, per file

Under the same streaming protocol, both sides get:

- the same input samples;
- a fresh stream;
- 100 ms chunks (fast-dpdfnet's `process_chunk` on the Python side);
- silence padded at the end;
- the same trim.

Any difference is then the port alone. The figures are from `eval/results/summary.json` (`agreement`) and
cover 3,377 files.

| comparison | worst max abs diff | worst SNR (dB) | median SNR (dB) |
|---|---:|---:|---:|
| JS fp32 vs Python fp32, same streaming protocol | 6.88e-06 | 110.4 | 134.5 |
| JS qint8 vs Python qint8, same streaming protocol | 5.71e-03 | 49.1 | 67.6 |
| Python qint8 vs Python fp32 (what 8 bits cost) | 5.57e-02 | 28.1 | 53.2 |
| JS fp32 stream vs Python fp32 `enhance()` | 7.09e-02 | 25.8 | 57.8 |
| the same, ignoring the first second | 1.18e-02 | 33.1 | 60.3 |

The same comparisons broken down by set:

| comparison | Ceva (81) worst / median dB | VoiceBank+DEMAND (824) | re-mix (2,472) |
|---|---:|---:|---:|
| JS fp32 vs Python fp32, stream | 110.5 / 129.7 | 110.4 / 134.6 | 114.3 / 134.4 |
| JS qint8 vs Python qint8, stream | 51.6 / 59.0 | 54.6 / 68.7 | 49.1 / 67.3 |
| Python qint8 vs Python fp32 | 28.1 / 46.5 | 34.5 / 54.2 | 30.0 / 53.0 |

- **fp32 is the port alone.** At 110 dB or more, with a largest difference of 6.9e-6, the remaining
  difference is float rounding.
- **qint8 adds a runtime difference.** onnxruntime-web's WebAssembly int8 kernels differ from onnxruntime's
  native x86 kernels. Even so, the JS-to-Python gap (median 68 dB) is smaller than the gap between the 8-bit
  and fp32 models themselves (median 53 dB).
- **`enhance()` differs by protocol, not by port.** `enhance()` reflect-pads the start and seeds the STFT
  with it, while a stream starts from zeros. The recurrent state carries that difference for a few seconds.
  It matters most on 2–3 s utterances, which is why ignoring the first second raises the worst case from
  25.8 to 33.1 dB.

**On the test fixture.** `npm test` checks the same thing on the 8.9 s fixture, fast-dpdfnet's
`scenario1_voices_1_noisy.wav`. It prints a largest difference of 4.68e-6 (121.4 dB) for fp32, and 61.5 dB
for qint8. On that file, the 8-bit model is about 54 dB from fp32 (the figure in the test's comments).

### 3.2 Mean quality: Python vs JS

These are the largest differences between means across all three data sets and every SNR band (from
`summary.json`):

| metric | Python fp32 vs JS fp32 | spread of Python fp32, JS fp32, JS qint8 |
|---|---:|---:|
| PESQ-WB | 0.014 | 0.019 |
| STOI | 0.0005 | 0.0007 |
| ESTOI | 0.0002 | 0.0004 |
| SI-SNR (dB) | 0.004 | 0.011 |

- **The largest Python-vs-JS gaps are on the short VoiceBank+DEMAND files.** There the stream's cold start
  differs from `enhance()`'s padded start ([7.3](#73-per-file-pesq-is-jumpy)).
- **Pooled by noise scene on the long Ceva clips,** the three systems spread by up to 0.027 PESQ (street)
  and 0.063 dB SI-SNR (office). That spread comes from qint8 against fp32, not from the port.

### 3.3 Against Ceva's own published output

These are the 27 Spanish clips (9 scenes × 3 SNRs) for which Ceva publishes the DPDFNet-baseline output:

| | PESQ-WB | STOI | ESTOI | SI-SNR (dB) |
|---|---:|---:|---:|---:|
| Noisy | 1.36 | 0.845 | 0.669 | 0.28 |
| Python fp32 | 3.17 | 0.926 | 0.842 | 13.30 |
| JS fp32 | 3.17 | 0.926 | 0.842 | 13.30 |
| JS qint8 | 3.15 | 0.926 | 0.842 | 13.30 |
| Ceva's published output | 3.16 | 0.926 | 0.842 | 13.30 |

- **Ceva's files are aligned.** They lag the clean reference by 0 samples, while the trimmed JS and Python
  outputs lag by 480 (`quality_ceva.json`).
- **Sample by sample:**
  - `eval/RESULTS.md` reports that the aligned JS fp32 output is 53–65 dB SNR from Ceva's files (median
    60 dB). The per-file values for that comparison were not kept in `eval/results/`.
  - The two are close but not bit-identical: Ceva's files are 16-bit PCM, and they come from a different
    export and runtime.

## 4. Performance

### 4.1 Speed per chunk, one stream, 1 thread

- **Audio:** the 8.9 s fixture, looped, with the model state carried across chunks.
- **Runs:** each run is a fresh Node process or a fresh browser. It does 60 warm-up chunks, then times
  1,500 / 1,000 / 600 / 400 chunks for T = 1 / 2 / 4 / 10.
- **What the table shows:** the median of 5 run medians, with the range of those medians in brackets.
- **Share of one core:** ms per chunk divided by chunk length.
- **Model and DSP:** "model" is the tensor building, `session.run` and reading the outputs. "DSP" is
  `prepareStep` plus `finishStep`: STFT, features, inverse DFT and overlap-add.
- **Timer resolution:** Chrome rounds `performance.now()` to 0.1 ms in a plain page.

| setup | model | T (chunk) | median ms (range) | p95 ms | share of one core | model ms | DSP ms | DSP share |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Node | fp32 | 1 (10 ms) | 0.90 (0.83–1.27) | 1.74 | 9.0% | 0.67 | 0.23 | 24% |
| Node | fp32 | 2 (20 ms) | 1.39 (1.28–1.42) | 2.29 | 7.0% | 0.95 | 0.44 | 31% |
| Node | fp32 | 4 (40 ms) | 2.52 (2.42–2.64) | 3.63 | 6.3% | 1.64 | 0.87 | 35% |
| Node | fp32 | 10 (100 ms) | 5.30 (5.20–6.89) | 8.01 | 5.3% | 3.13 | 2.16 | 41% |
| Node | qint8 | 10 (100 ms) | 7.44 (5.63–9.55) | 10.18 | 7.4% | 4.85 | 2.54 | 38% |
| Chrome worker | fp32 | 1 (10 ms) | 1.00 (0.90–1.80) | 1.90 | 10% | 0.80 | 0.30 | 24% |
| Chrome worker | fp32 | 2 (20 ms) | 1.40 (1.20–1.50) | 2.40 | 7.0% | 0.90 | 0.50 | 32% |
| Chrome worker | fp32 | 4 (40 ms) | 2.50 (2.30–4.30) | 4.00 | 6.3% | 1.60 | 0.90 | 36% |
| Chrome worker | fp32 | 10 (100 ms) | 5.00 (5.00–5.40) | 7.10 | 5.0% | 2.90 | 2.20 | 43% |
| Chrome worker | qint8 | 10 (100 ms) | 6.00 (5.70–6.80) | 8.50 | 6.0% | 3.80 | 2.20 | 36% |

- **Node and Chrome perform alike.** Chrome ranged from 11% slower (fp32, T = 1) to 19% faster (qint8),
  which is within the run-to-run spread.
- **The qint8 model is not faster in WebAssembly.** Per 100 ms chunk it took 6.0 against 5.0 ms in Chrome,
  and 7.4 against 5.3 ms in Node.
- **The p95 chunk is far inside its deadline.**
  - At T = 1, p95 is 1.74 ms (Node) and 1.90 ms (Chrome), against a 10 ms budget.
  - At T = 10, the slowest p95 is 10.18 ms (Node, qint8), against 100 ms.

### 4.2 Threads

These runs used a cross-origin isolated page (COOP/COEP), one stream, `numThreads` 1, 2 and 4. Each cell
is the median ms per chunk, with the range of 5 run medians in brackets.

| model | T | 1 thread | 2 threads | 4 threads |
|---|---|---:|---:|---:|
| fp32 | 1 | 0.95 (0.89–1.98) | 0.89 (0.68–1.25) | 1.13 (0.93–1.29) |
| fp32 | 2 | 1.82 (1.53–2.93) | 1.62 (0.99–1.93) | 1.29 (1.06–2.19) |
| fp32 | 4 | 2.44 (2.20–3.21) | 1.95 (1.92–2.88) | 2.19 (2.12–3.04) |
| fp32 | 10 | 5.11 (5.02–7.15) | 4.43 (4.02–6.23) | 6.23 (3.60–6.53) |
| qint8 | 10 | 5.82 (5.67–7.73) | 5.47 (4.90–6.16) | 7.11 (5.86–8.33) |

In Node, fp32 at T = 10 took 5.30 ms with 1 thread, 6.48 ms with 2 and 9.39 ms with 4 (one run each).

**Verdict: keep `numThreads = 1`.**

- **Two threads gain little.** They lowered the median by 6–20% in every Chrome row, but every 2-thread
  range overlaps the 1-thread range. They shorten only the model part (2.93 to 2.23 ms at T = 10); the DSP
  stays on one thread.
- **Four threads are mixed.** They were faster than one thread at T = 2 and T = 4, and slower at T = 1,
  T = 10 and for qint8.
- **Node gets slower.** In Node, both 2 and 4 threads were slower.
- **Threads have costs.** They need COOP/COEP headers and occupy extra cores.
- **For several streams, use several workers** rather than more threads per stream.

### 4.3 DSP vs model, and the FFT question

- **The JS signal processing costs about 0.22 ms per 10 ms frame:** 0.11 ms forward and 0.11 ms inverse.
- **Its share grows with chunk length.** It is 24% of the time per chunk at T = 1, and 41–43% at T = 10,
  where it takes 2.2 ms of the 5.0–5.3 ms per 100 ms chunk. That is about 2.2% of one core per stream.
- **The DFT dominates.** By operation count, the direct 320-point DFT is about 97% of that time:
  2 × 161 × 320 complex multiply-adds per frame, against about 5 k for the ERB filterbank.

**Recommendation: replace the direct DFT with a real 320-point FFT.** It is an optimisation, not a blocker.

- **It must be a true 320-point FFT** (mixed radix 5 × 64). A zero-padded power-of-two FFT is not
  equivalent.
- **Estimated saving.** It should cut the DSP by roughly 10×, taking T = 10 from about 5.2 to about 3.2 ms
  per chunk: 35–40% less, or 20–25% at T = 1. This is an estimate from operation counts and the measured
  split; no FFT was measured.
- **Latency does not change.**
- **Parity must hold.** Re-run the parity tests after the change: fp32 parity is 121 dB on the fixture and
  at least 110 dB on the evaluation set.
- **When it matters:** it is worth doing before targeting phones or running several streams at once.

### 4.4 Load time (creating the session), ms

Each figure is the median, with the range in brackets.

| where | fp32 | qint8 |
|---|---:|---:|
| Node, cold (fresh process, includes WebAssembly compile; 7 runs) | 294 (222–385) | 645 (471–713) |
| Node, hot (later `create` in the same process) | 49 (31–89) | 241 (204–620) |
| Chrome worker, cold (new browser, empty cache; 7 launches) | 260 (231–320) | 541 (450–627) |
| Chrome worker, warm (second worker, HTTP cache filled) | 295 (262–317) | 577 (520–608) |
| Chrome worker, hot (repeat `create` in one worker) | 39 (25–59) | 205 (179–355) |

- **Cold Chrome adds two small costs on top.** Importing the ort JS takes about 10 ms, and fetching the
  model and `dpdfnet.json` from localhost takes 17–35 ms. Real network time is extra; the download sizes are
  in [4.5](#45-download-and-package-sizes).
- **The HTTP cache did not make `create` faster.** The time goes into WebAssembly compile and instantiate,
  and into graph optimisation, not into download.
- **qint8 loads about twice as slowly as fp32**, even though it is the smaller file. The extra time is graph
  optimisation of the quantised operators.

### 4.5 Download and package sizes

Sizes are in bytes. gzip is level 9 and brotli is quality 11 (from `bench/results/sizes.json`).

| file | raw | gzip | brotli |
|---|---:|---:|---:|
| `ort-wasm-simd-threaded.wasm` (the runtime, loaded in Node and Chrome) | 14,848,852 | 3,792,479 | 2,449,236 |
| `dpdfnet_bt_fp32.onnx` | 8,674,765 | 7,994,245 | 7,911,784 |
| `dpdfnet_bt_t10_qint8.onnx` | 3,066,531 | 2,427,458 | 2,371,555 |
| `dpdfnet.json` | 31,904 | 2,140 | 1,666 |
| `ort.wasm.min.mjs` (the JS API, as the bench loaded it; the default `onnxruntime-web/wasm` entry, `ort.wasm.bundle.min.mjs`, 77,024 bytes raw, holds this and the glue below in one file) | 53,725 | 17,161 | 15,409 |
| `ort-wasm-simd-threaded.mjs` (Emscripten glue) | 24,738 | 9,159 | 8,138 |

**First-visit download** (runtime + model + settings + JS):

| | raw | gzip | brotli |
|---|---:|---:|---:|
| with qint8 | 18.0 MB | 6.3 MB | 4.9 MB |
| with fp32 | 23.6 MB | 11.8 MB | 10.4 MB |

- **fp32 barely compresses:** 8.7 MB raw, 8.0 MB gzip.
- **Use the plain `onnxruntime-web/wasm` entry.** The package's other WebAssembly builds are far larger:
  jsep 29.5 MB, asyncify 28.7 MB and jspi 17.9 MB raw.
- **npm package.** `npm pack --dry-run` lists 19 files, 2.5 MB packed and 3.2 MB unpacked, almost all of it
  the qint8 model.
  - The JS sources are a few tens of KB.
  - The source-size row in `sizes.json` (12,431 bytes) was measured when `src/` held 3 files; it now holds
    8.

### 4.6 Memory

| where | model | WebAssembly heap after create | JS heap used | process |
|---|---|---:|---|---|
| Node | fp32 | 33.3 MB | 6.5 MB (+24.2 MB external buffers) | RSS +116 MB on create (includes the 14.8 MB wasm module); 238 MB total after 460 chunks |
| Node | qint8 | 23.1 MB | 6.5 MB (+18.8 MB external) | RSS +138 MB on create |
| Chrome worker | fp32 | 33.3 MB | not measurable in a worker | not measured |
| Chrome worker | qint8 | 23.1 MB | not measurable in a worker | not measured |

The fp32 WebAssembly heap did not grow while running: it was 33.3 MB after 460 chunks, the same as after
create. qint8 was not measured after running.

### 4.7 Delay and latency budget

**The measurement.** The whitened cross-correlation of output against input peaks at **800 samples
(50 ms)**. This holds for fp32 at T = 10, fp32 at T = 1 and qint8 at T = 10, in 7 of 8 one-second windows.
In the remaining window, the third second, the cleaned output is silent. Output sample *i* is the denoised
input sample *i* − 800.

**Where the delay comes from:**

| part | samples | ms | how it is known |
|---|---:|---:|---|
| STFT and overlap-add (320-sample window, 160-sample hop) | 160 | 10 | `npm test`: with a pass-through stand-in model, the output is the input exactly one hop later |
| inside the model | 640 | 40 | the measured 800 minus the 160 above (4 frames) |
| **total** (`DELAY_SAMPLES`) | **800** | **50** | measured by cross-correlation, above |

- **This split is derived in this report.** It is not a result-file figure.
- **The model's 4 frames match the export code.** In fast-dpdfnet's `batched_export.py`, the mask is applied
  to the spectrum held back 2 frames (`mask_spec_buf`), and the deep-filter output is taken 2 frames into a
  4-frame buffer (`df_spec_buf`).

**Added delay for a live microphone.** This adds three parts:

- the stream delay;
- the wait for a chunk to fill (the first sample of a chunk has to wait for the rest);
- compute (Chrome median).

Device capture and playback buffers come on top and were not measured.

| T | chunk | stream delay | chunk wait | compute | added end to end |
|---|---|---:|---:|---:|---:|
| 1 | 10 ms | 50 ms | 10 ms | 1.0 ms | about 61 ms |
| 4 | 40 ms | 50 ms | 40 ms | 2.5 ms | about 93 ms |
| 10 | 100 ms | 50 ms | 100 ms | 5.0 ms (qint8: 6.0) | about 155 ms |

- **The packaged worker always uses 100 ms chunks.** The qint8 model exists only for T = 10, so the default
  setup is the 155 ms row.
- **Shorter chunks need fp32 and the core.** The 10 ms and 40 ms rows need the fp32 model through
  `dpdfnet-web/core`.
- **Compute is never the limit.** It uses 10% of the real-time budget at T = 1 and 5–6% at T = 10.

## 5. Quality

Every number in this section comes from `eval/results/summary.json`. Outputs are aligned as described in
[2.5](#25-alignment-protocol).

### 5.1 Ceva's evaluation set: Spanish, French and German, 81 long clips

PESQ was computed on each whole clip (112–139 s, including speech-free stretches).

| SNR | files | metric | Noisy | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---:|---|---:|---:|---:|---:|---:|
| all | 81 | PESQ-WB | 1.31 | 3.06 | 3.06 | 3.04 | 3.04 |
| 0 dB | 27 | PESQ-WB | 1.19 | 2.58 | 2.58 | 2.56 | 2.56 |
| 5 dB | 27 | PESQ-WB | 1.28 | 3.11 | 3.11 | 3.10 | 3.10 |
| 10 dB | 27 | PESQ-WB | 1.46 | 3.47 | 3.47 | 3.46 | 3.46 |
| all | 81 | STOI | 0.828 | 0.912 | 0.912 | 0.912 | 0.912 |
| 0 dB | 27 | STOI | 0.737 | 0.857 | 0.857 | 0.857 | 0.857 |
| 5 dB | 27 | STOI | 0.841 | 0.924 | 0.924 | 0.924 | 0.924 |
| 10 dB | 27 | STOI | 0.906 | 0.956 | 0.956 | 0.956 | 0.956 |
| all | 81 | ESTOI | 0.645 | 0.824 | 0.824 | 0.823 | 0.823 |
| 0 dB | 27 | ESTOI | 0.505 | 0.730 | 0.730 | 0.729 | 0.729 |
| 5 dB | 27 | ESTOI | 0.653 | 0.840 | 0.840 | 0.840 | 0.840 |
| 10 dB | 27 | ESTOI | 0.777 | 0.901 | 0.901 | 0.901 | 0.901 |
| all | 81 | SI-SNR (dB) | 0.33 | 13.34 | 13.34 | 13.34 | 13.34 |
| 0 dB | 27 | SI-SNR (dB) | −4.66 | 9.22 | 9.22 | 9.22 | 9.22 |
| 5 dB | 27 | SI-SNR (dB) | 0.26 | 13.51 | 13.51 | 13.51 | 13.51 |
| 10 dB | 27 | SI-SNR (dB) | 5.39 | 17.31 | 17.31 | 17.30 | 17.30 |

The noisy SI-SNR sits below the SNR label because the labels are Ceva's own definition and the clips contain
pauses.

### 5.2 By noise scene (Ceva subset, all SNRs pooled)

Each cell reads noisy → JS fp32. The brackets hold Python fp32 and JS qint8.

| noise | PESQ-WB | STOI | SI-SNR (dB) |
|---|---|---|---|
| airport | 1.27 → 2.88 (2.88, 2.87) | 0.789 → 0.883 (0.883, 0.883) | 0.4 → 12.4 (12.4, 12.4) |
| car | 1.35 → 3.44 (3.44, 3.43) | 0.890 → 0.951 (0.951, 0.951) | 0.2 → 14.6 (14.6, 14.6) |
| office | 1.28 → 2.79 (2.79, 2.79) | 0.821 → 0.909 (0.909, 0.909) | 0.5 → 12.4 (12.4, 12.5) |
| pub | 1.26 → 2.83 (2.83, 2.82) | 0.779 → 0.885 (0.885, 0.885) | 0.4 → 12.7 (12.7, 12.7) |
| rain | 1.31 → 3.13 (3.12, 3.10) | 0.832 → 0.923 (0.923, 0.923) | 0.5 → 13.4 (13.4, 13.4) |
| restaurant | 1.24 → 2.71 (2.71, 2.69) | 0.780 → 0.878 (0.878, 0.878) | 0.5 → 12.2 (12.2, 12.2) |
| street | 1.21 → 2.98 (2.98, 2.95) | 0.769 → 0.880 (0.880, 0.880) | 0.1 → 12.8 (12.8, 12.8) |
| subway | 1.42 → 3.14 (3.14, 3.11) | 0.859 → 0.932 (0.932, 0.932) | 0.2 → 13.6 (13.6, 13.5) |
| train | 1.43 → 3.61 (3.61, 3.61) | 0.930 → 0.970 (0.970, 0.970) | 0.2 → 16.0 (16.0, 16.0) |

Babble-like scenes end lowest: restaurant, office, pub and airport. Stationary vehicle noise ends highest:
train and car.

### 5.3 VoiceBank+DEMAND test set: 824 English utterances

| SNR | files | metric | Noisy | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---:|---|---:|---:|---:|---:|---:|
| all | 824 | PESQ-WB | 1.97 | 2.54 | 2.55 | 2.56 | 2.55 |
| 2.5 dB | 207 | PESQ-WB | 1.42 | 2.23 | 2.23 | 2.23 | 2.23 |
| 7.5 dB | 206 | PESQ-WB | 1.76 | 2.54 | 2.54 | 2.54 | 2.54 |
| 12.5 dB | 207 | PESQ-WB | 2.10 | 2.59 | 2.60 | 2.60 | 2.59 |
| 17.5 dB | 204 | PESQ-WB | 2.60 | 2.83 | 2.85 | 2.85 | 2.83 |
| all | 824 | STOI | 0.921 | 0.917 | 0.917 | 0.917 | 0.917 |
| 2.5 dB | 207 | STOI | 0.868 | 0.892 | 0.892 | 0.893 | 0.893 |
| 7.5 dB | 206 | STOI | 0.919 | 0.919 | 0.919 | 0.920 | 0.920 |
| 12.5 dB | 207 | STOI | 0.940 | 0.922 | 0.921 | 0.922 | 0.922 |
| 17.5 dB | 204 | STOI | 0.957 | 0.936 | 0.935 | 0.935 | 0.936 |
| all | 824 | ESTOI | 0.787 | 0.828 | 0.828 | 0.828 | 0.828 |
| 2.5 dB | 207 | ESTOI | 0.670 | 0.779 | 0.780 | 0.779 | 0.779 |
| 7.5 dB | 206 | ESTOI | 0.772 | 0.833 | 0.833 | 0.833 | 0.833 |
| 12.5 dB | 207 | ESTOI | 0.827 | 0.837 | 0.837 | 0.837 | 0.838 |
| 17.5 dB | 204 | ESTOI | 0.880 | 0.863 | 0.863 | 0.863 | 0.863 |
| all | 824 | SI-SNR (dB) | 8.45 | 18.73 | 18.73 | 18.72 | 18.72 |
| 2.5 dB | 207 | SI-SNR (dB) | 0.96 | 16.02 | 16.03 | 16.02 | 16.02 |
| 7.5 dB | 206 | SI-SNR (dB) | 6.03 | 18.45 | 18.45 | 18.44 | 18.45 |
| 12.5 dB | 207 | SI-SNR (dB) | 10.92 | 19.69 | 19.69 | 19.68 | 19.68 |
| 17.5 dB | 204 | SI-SNR (dB) | 15.98 | 20.77 | 20.77 | 20.76 | 20.76 |

- **The scoring checks out.** The noisy-input scores (PESQ-WB 1.97, STOI 0.921) match the figures commonly
  quoted for this test set.
- **Denoising costs intelligibility on cleaner speech.**
  - STOI goes down after denoising at 12.5 dB and 17.5 dB. ESTOI goes down only at 17.5 dB.
  - On the long Ceva clips, both go up at every SNR.
  - So on speech that is already fairly clean, the denoiser costs a little intelligibility.
- **It is not a cold start.** Every utterance is processed from a fresh state, but a warm start does not
  change STOI (0.917 cold and warm; [6.6](#66-where-the-vosk-loss-falls)).
- **Training data.** This evaluation does not establish whether the model saw VoiceBank+DEMAND in training.

### 5.4 The same English speech re-mixed at 0 / 5 / 10 dB: 2,472 files

| SNR | files | metric | Noisy | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---:|---|---:|---:|---:|---:|---:|
| all | 2472 | PESQ-WB | 1.69 | 2.41 | 2.42 | 2.42 | 2.41 |
| 0 dB | 824 | PESQ-WB | 1.37 | 2.19 | 2.19 | 2.20 | 2.19 |
| 5 dB | 824 | PESQ-WB | 1.66 | 2.42 | 2.43 | 2.43 | 2.43 |
| 10 dB | 824 | PESQ-WB | 2.04 | 2.62 | 2.63 | 2.63 | 2.62 |
| all | 2472 | STOI | 0.903 | 0.909 | 0.909 | 0.909 | 0.910 |
| 0 dB | 824 | STOI | 0.865 | 0.892 | 0.891 | 0.892 | 0.892 |
| 5 dB | 824 | STOI | 0.907 | 0.912 | 0.911 | 0.912 | 0.912 |
| 10 dB | 824 | STOI | 0.936 | 0.924 | 0.924 | 0.924 | 0.925 |
| all | 2472 | ESTOI | 0.742 | 0.811 | 0.811 | 0.811 | 0.811 |
| 0 dB | 824 | ESTOI | 0.659 | 0.776 | 0.776 | 0.775 | 0.775 |
| 5 dB | 824 | ESTOI | 0.748 | 0.816 | 0.816 | 0.816 | 0.816 |
| 10 dB | 824 | ESTOI | 0.818 | 0.842 | 0.842 | 0.842 | 0.842 |
| all | 2472 | SI-SNR (dB) | 5.00 | 17.69 | 17.69 | 17.69 | 17.69 |
| 0 dB | 824 | SI-SNR (dB) | 0.00 | 15.75 | 15.75 | 15.75 | 15.75 |
| 5 dB | 824 | SI-SNR (dB) | 5.00 | 17.86 | 17.86 | 17.86 | 17.86 |
| 10 dB | 824 | SI-SNR (dB) | 10.00 | 19.46 | 19.45 | 19.45 | 19.45 |

### 5.5 Level

The table shows the JS fp32 RMS ratios in dB, as means over files:

| set | SNR | output / input, whole file | output / input, speech frames | output / clean, speech frames |
|---|---|---:|---:|---:|
| Ceva clips | 0 dB | −6.5 | −2.9 | −0.6 |
| | 5 dB | −3.1 | −1.1 | −0.2 |
| | 10 dB | −1.2 | −0.4 | −0.1 |
| VoiceBank+DEMAND | 2.5 dB | −2.7 | −2.5 | −0.1 |
| | 17.5 dB | −0.2 | −0.2 | −0.1 |
| re-mix | 0 dB | −3.2 | −3.0 | −0.1 |

- **The level drop is the removed noise.** The speech itself stays within 0.1–0.6 dB of the clean recording.
- **No gain stage is needed after the denoiser.** Loudness does not explain the speech-recognition results
  below.

## 6. Speech recognition

### 6.1 Vosk small en-US: VoiceBank+DEMAND, all 824 utterances, true transcripts

WER is in %. Δ is in points; **bold** marks a 95% interval that excludes zero.

| SNR | files | clean | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---:|---:|---:|---:|---:|---|---:|
| all | 824 | 9.1 | 12.8 | 13.0 | 13.2 | +0.2 [−0.5, +1.0] | 93 / 118 |
| 2.5 dB | 207 | 9.6 | 20.6 | 18.1 | 18.4 | **−2.5 [−4.7, −0.5]** | 47 / 37 |
| 7.5 dB | 206 | 9.4 | 11.7 | 12.8 | 13.0 | +1.0 [−0.2, +2.3] | 21 / 32 |
| 12.5 dB | 207 | 7.4 | 8.7 | 9.1 | 9.2 | +0.3 [−0.8, +1.5] | 17 / 21 |
| 17.5 dB | 204 | 10.2 | 9.8 | 12.0 | 12.2 | **+2.1 [+0.9, +3.6]** | 8 / 28 |

### 6.2 Vosk small en-US: re-mixed at 0 / 5 / 10 dB, all 2,472 files, true transcripts

| SNR | files | clean | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---:|---:|---:|---:|---:|---|---:|
| all | 2472 | 9.2 | 14.7 | 14.5 | 14.5 | −0.2 [−0.7, +0.3] | 359 / 386 |
| 0 dB | 824 | 9.1 | 20.8 | 18.5 | 18.5 | **−2.3 [−3.4, −1.1]** | 180 / 140 |
| 5 dB | 824 | 9.2 | 12.9 | 13.6 | 13.5 | +0.7 [−0.1, +1.6] | 103 / 133 |
| 10 dB | 824 | 9.2 | 10.4 | 11.4 | 11.5 | **+1.0 [+0.3, +1.6]** | 76 / 113 |

- **A pseudo-reference gives the same picture.** Scored against Vosk's own transcript of the clean
  recording, the re-mix gives −2.4 [−3.5, −1.4] at 0 dB and +0.5 [−0.2, +1.3] at 10 dB. VoiceBank+DEMAND
  gives −1.6 [−3.7, +0.7] at 2.5 dB and +1.1 [−0.3, +2.6] at 17.5 dB.
- **qint8 behaves like fp32 for Vosk.** Their WERs are within 0.3 points of each other in every row.

### 6.3 Whisper small: English, stratified subset, true transcripts

- **The subset.** It has 30 utterances per SNR band: 120 VoiceBank+DEMAND files, plus 30 utterances × 3
  SNRs of the re-mix.
- **Why a subset.** Whisper pads every 2–3 s utterance to its 30 s window, so the full 3,296 transcriptions
  per condition were out of the time budget.
- **Resolution.** Each band has about 200 reference words, so one word is about 0.5 WER points.

| set | SNR | files | clean | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---:|---:|---:|---:|---:|---|---:|
| VoiceBank+DEMAND | all | 120 | 3.4 | 4.8 | 6.1 | 6.3 | +1.4 [−0.6, +3.5] | 4 / 9 |
| | 2.5 dB | 30 | 4.4 | 8.9 | 10.7 | 11.1 | +1.8 [−2.4, +9.0] | 2 / 2 |
| | 7.5 dB | 30 | 3.7 | 5.0 | 6.6 | 6.6 | +1.7 [−3.3, +6.3] | 1 / 4 |
| | 12.5 dB | 30 | 4.3 | 4.3 | 5.8 | 5.8 | +1.4 [+0.0, +4.0] | 0 / 2 |
| | 17.5 dB | 30 | 1.0 | 0.5 | 1.0 | 1.0 | +0.5 [−1.2, +3.0] | 1 / 1 |
| re-mix | all | 90 | 2.5 | 4.5 | 5.9 | 6.2 | +1.3 [−1.3, +3.5] | 2 / 11 |
| | 0 dB | 30 | 2.5 | 7.5 | 9.5 | 10.6 | +2.0 [−4.7, +8.4] | 1 / 6 |
| | 5 dB | 30 | 2.5 | 2.5 | 4.5 | 4.5 | **+2.0 [+0.5, +4.1]** | 0 / 4 |
| | 10 dB | 30 | 2.5 | 3.5 | 3.5 | 3.5 | +0.0 [−1.5, +1.4] | 1 / 1 |

Denoising made 9 of 120 and 11 of 90 files worse, and 4 and 2 better.

### 6.4 Whisper small: long multilingual clips, pseudo-reference

- **The clips.** There are 27 Ceva clips, one per SNR × noise scene, with the language drawn at random:
  11 German, 10 French and 6 Spanish.
- **The reference.** There are no transcripts, so the reference is Whisper's own transcript of the clean
  recording. These numbers measure agreement with that transcript, not accuracy.

| decoding | SNR | files | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse | CER noisy → fp32 |
|---|---|---:|---:|---:|---:|---|---:|---|
| no VAD | all | 27 | 41.0 | 60.3 | 50.1 | **+19.3 [+5.1, +36.4]** | 8 / 17 | 25.6 → 35.4 |
| | 0 dB | 9 | 67.9 | 113.6 | 94.2 | **+45.7 [+4.6, +92.7]** | 1 / 7 | 39.5 → 66.7 |
| | 5 dB | 9 | 43.5 | 59.6 | 48.0 | **+16.1 [+1.3, +32.1]** | 2 / 7 | 29.8 → 33.7 |
| | 10 dB | 9 | 15.5 | 15.4 | 14.2 | −0.1 [−6.1, +5.8] | 5 / 3 | 9.4 → 9.4 |
| VAD filter | all | 27 | 29.0 | 27.9 | 27.7 | −1.0 [−12.0, +5.8] | 6 / 19 | 17.8 → 15.0 |
| | 0 dB | 9 | 37.2 | 43.2 | 42.7 | **+6.0 [+1.2, +10.5]** | 2 / 6 | 20.6 → 23.2 |
| | 5 dB | 9 | 38.4 | 25.2 | 24.7 | −13.2 [−40.9, +3.2] | 3 / 5 | 27.2 → 13.3 |
| | 10 dB | 9 | 12.8 | 17.4 | 17.5 | **+4.6 [+1.4, +9.2]** | 1 / 8 | 6.4 → 9.4 |

**Without VAD, the large numbers come from repetition loops**, where Whisper repeats one phrase dozens of
times. Counted as a 4-word phrase appearing 5 or more times:

- clean 0, noisy 2, JS fp32 5, JS qint8 5 clips;
- without the 7 clips that loop in any condition, WER goes 20.3 → 22.8 (+2.4 [−1.9, +6.3]).

**With faster-whisper's VAD filter, loops nearly vanish** (noisy 1, denoised 0):

- denoised audio is worse on 19 of 27 clips and better on 6;
- the pooled difference, −1.0 [−12.0, +5.8], is pulled down by the one noisy clip at 5 dB that still loops;
- without that clip, WER goes 22.5 → 26.6 (+4.1 [+1.9, +6.7]). That clip was chosen after seeing the
  results, so read this as indicative.

### 6.5 Did quality gains carry over to recognition?

| recogniser | where denoising helps | where it hurts | overall |
|---|---|---|---|
| Vosk small (Kaldi-class, the kind of model a browser can run) | 0 dB re-mix: −2.3 [−3.4, −1.1]; 2.5 dB: −2.5 [−4.7, −0.5] | 10 dB re-mix: +1.0 [+0.3, +1.6]; 17.5 dB: +2.1 [+0.9, +3.6] | no change: +0.2 [−0.5, +1.0] (VoiceBank), −0.2 [−0.7, +0.3] (re-mix) |
| Whisper small, English subset | nowhere significant | 5 dB re-mix: +2.0 [+0.5, +4.1] | +1.4 [−0.6, +3.5] and +1.3 [−1.3, +3.5]; worse 2–6 times as often as better |
| Whisper small, long clips | nowhere significant (with VAD) | 0 dB and 10 dB with VAD; more loops without VAD | worse on 19 of 27 clips with VAD |

### 6.6 Where the Vosk loss falls

**Method.** Every result above starts the denoiser from a fresh state. `warm_start.py` re-ran JS fp32 on all
824 VoiceBank+DEMAND utterances in a "warm" setup:

- each file got 2 s of its own noise first (`noisy − clean`, looped);
- that part of the output was then dropped;
- Vosk's errors were split into the first two reference words of each utterance and the rest.

This is a noise-only pre-roll. It says nothing about a stream that is already carrying speech, and because
the looped noise joins straight onto the utterance, small warm-vs-cold differences are not interpretable.

| SNR | Vosk WER noisy / cold / warm | warm − cold [95% CI] | first 2 words: noisy / cold / warm | cold − noisy [95% CI] | rest: noisy / cold / warm | cold − noisy [95% CI] |
|---|---|---|---|---|---|---|
| all | 12.8 / 13.0 / 13.5 | +0.5 [+0.2, +0.8] | 14.4 / 16.0 / 17.5 | +1.6 [−0.1, +3.3] | 12.2 / 11.9 / 12.1 | −0.2 [−1.1, +0.6] |
| 2.5 dB | 20.6 / 18.1 / 18.2 | +0.1 [−0.7, +1.0] | 22.2 / 21.3 / 23.2 | −1.0 [−5.8, +3.6] | 20.1 / 17.0 / 16.4 | **−3.0 [−5.5, −0.8]** |
| 7.5 dB | 11.7 / 12.8 / 13.1 | +0.4 [−0.2, +1.0] | 13.6 / 14.8 / 16.0 | +1.2 [−1.5, +4.1] | 11.1 / 12.0 / 12.1 | +0.9 [−0.6, +2.6] |
| 12.5 dB | 8.7 / 9.1 / 9.8 | +0.7 [+0.2, +1.3] | 9.7 / 11.1 / 12.8 | +1.4 [−1.7, +4.3] | 8.4 / 8.3 / 8.7 | −0.1 [−1.3, +1.1] |
| 17.5 dB | 9.8 / 12.0 / 12.8 | +0.8 [+0.3, +1.5] | 12.3 / 16.9 / 18.1 | **+4.7 [+2.5, +7.4]** | 9.0 / 10.2 / 10.9 | +1.2 [+0.0, +2.7] |

PESQ-WB was 1.97 / 2.55 / 2.49 and STOI 0.921 / 0.917 / 0.917 (noisy / cold / warm).

`onset_level.py` measured the output-to-clean level (median over files, dB) at three points in each
utterance:

- a quiet **lead-in** before speech, 20–30 dB below the utterance's peak (median 480 ms);
- the **first 150 ms** of speech;
- **later** speech.

| SNR | lead-in: noisy / cold / warm | first 150 ms of speech | later speech |
|---|---|---|---|
| all | +10.81 / −15.55 / −18.16 | +0.24 / −0.05 / −0.07 | +0.32 / −0.08 / −0.08 |
| 2.5 dB | +18.68 / −17.21 / −20.32 | +1.02 / −0.06 / −0.07 | +1.62 / −0.09 / −0.10 |
| 7.5 dB | +13.51 / −14.89 / −17.54 | +0.41 / −0.05 / −0.07 | +0.57 / −0.08 / −0.08 |
| 12.5 dB | +8.89 / −16.16 / −17.63 | +0.13 / −0.04 / −0.05 | +0.19 / −0.07 / −0.08 |
| 17.5 dB | +5.01 / −14.16 / −17.28 | +0.04 / −0.07 / −0.07 | +0.06 / −0.08 / −0.08 |

What the two tables show:

- **Where the gains and losses fall.** At 2.5 dB the gain is on the body of the utterance (−3.0 points). At
  17.5 dB the loss is mostly on the first two words (+4.7 points, against +1.2 on the rest).
- **Not a cold start.** The noise pre-roll does not remove the loss; warm is, if anything, slightly worse.
- **Loud onsets keep their level.** The first 150 ms of speech come out at −0.05 dB, like later speech.
- **The quiet lead-in loses about 16 dB more.** That stretch can hold breaths, room tone and weak first
  consonants, so its removal is consistent with a first-word loss. Whether it is the cause was not tested.
- **The threshold was chosen after a first try.** The 20 dB onset threshold followed a first try at 30 dB,
  which put the "onset" window inside the lead-in.

### 6.7 Verdict and practical advice

- **The answer to fast-dpdfnet issue #5.** The issue asks for a downstream speech-recognition check. For
  this model, the large PESQ, STOI and SI-SNR gains do not carry over to recognition.
  - The small Kaldi-class recogniser gains about 2 WER points in heavy noise and loses 1 to 2 points on
    cleaner audio.
  - Whisper small does not gain anywhere, and it leans worse.
- **In front of Whisper-class recognisers,** send the original (noisy) audio. If you also need clean audio
  for listening, run the denoiser in parallel.
- **In front of a small Kaldi-class recogniser,** use the denoiser only when the input is known to be very
  noisy (about 2.5 dB SNR or worse). Otherwise, send the original.
- **For listening** (calls, recordings, playback), the quality gains in [section 5](#5-quality) apply.
- **qint8 or fp32 makes no practical difference** for Vosk (at most 0.3 points apart against the true transcripts). For Whisper on long
  clips without VAD, both trigger repetition loops on the same number of clips (5).

## 7. Findings and caveats

### 7.1 The delay is 800 samples; `enhance()` compensates 320

This is a finding for fast-dpdfnet at commit 87b4d58, with the DPDFNet baseline checkpoint used here.

- **What `enhance()` does.** It returns `[320 : 320 + len]` of its output (`streamer.py`), and describes this
  as exact look-ahead compensation.
- **What it leaves.** The stream's total delay is 800 samples: 160 from the STFT and overlap-add, and 640
  (4 frames) inside the model ([4.7](#47-delay-and-latency-budget)). So the returned output still lags its input
  by 480 samples (30 ms).
- **The evidence:**
  - All 3,377 evaluation files, for both the fp32 and qint8 exports, lag the clean reference by exactly 480
    after the 320-sample trim, and by 0 after dropping 800.
  - The JS stream shows the same.
  - Ceva's published outputs lag by 0.
  - The benchmark's cross-correlation of stream output against input also peaks at 800.
- **What the 30 ms costs.** Scored without the extra 480-sample shift, the same JS fp32 output loses:

| metric | Ceva subset, 320 trim | Ceva subset, aligned | VoiceBank+DEMAND, 320 trim | aligned | re-mix, 320 trim | aligned |
|---|---:|---:|---:|---:|---:|---:|
| PESQ-WB | 3.05 | 3.06 | 2.54 | 2.55 | 2.41 | 2.42 |
| STOI | 0.464 | 0.912 | 0.486 | 0.917 | 0.482 | 0.909 |
| ESTOI | 0.395 | 0.824 | 0.317 | 0.828 | 0.314 | 0.811 |
| SI-SNR (dB) | −39.40 | 13.34 | −27.64 | 18.73 | −27.63 | 17.69 |

- **Why PESQ hardly moves.** PESQ realigns internally, so it hides the offset, while STOI and SI-SNR do
  not.
- **Who is affected:** anyone who scores `enhance()` output against a clean reference, or who aligns it
  with another signal such as an echo reference, video or word timestamps.
- **The fix for this checkpoint.** Dropping 800 samples aligned every file tested. dpdfnet-web exports this
  as `DELAY_SAMPLES` and removes it in the Node helper.

### 7.2 The Vosk loss is concentrated in the first words

At 17.5 dB, denoising adds 4.7 points of error on the first two words of each utterance, against 1.2 points
on the rest ([6.6](#66-where-the-vosk-loss-falls)). A 2 s noise pre-roll does not remove it, and loud onsets
keep their level. The quiet stretch before speech is taken about 16 dB lower. Whether that is the cause was
not tested.

### 7.3 Per-file PESQ is jumpy

On the 2–3 s VoiceBank+DEMAND and re-mix files, JS fp32 (streaming) and Python `enhance()` differ by more
than 0.1 PESQ on about 3% of files. The largest difference is 0.51 on VoiceBank+DEMAND and 0.93 on the
re-mix.

- **Other metrics usually move less, but not always.** Per-file STOI differs by up to 0.025.
- **An example where only PESQ moves.** `p257_251_snr10` (re-mix) scores PESQ 2.61 (JS) against 1.68
  (Python `enhance()`), while its STOI (0.950 against 0.951) and SI-SNR (17.26 against 17.26 dB) agree.
- **An example where the start-up difference shows in every metric.** `p232_294_snr10` scores STOI 0.938
  against 0.962 and SI-SNR 17.1 against 18.7 dB.
- **The cause.** Both come from the start-of-stream protocol
  ([3.1](#31-the-port-against-fast-dpdfnet-per-file)), which matters most on short files.
- **The long clips are steady.** On the long clips the per-file PESQ difference is at most 0.003.
- **What to do.** Compare means, not single files.
- **A caveat for the long clips.** PESQ was run on whole 2-minute files there, outside P.862's intended
  8–30 s range.

### 7.4 Whisper ran on a stratified subset

- **Coverage.** Whisper covered 210 English files (30 per SNR band) and 27 long clips, against 3,296 English
  files for Vosk. Its intervals are therefore wide.
- **Direction.** The direction is consistent: on English, denoised audio was worse 2.3 times (VoiceBank+DEMAND)
  and 5.5 times (re-mix) as often as better.
- **Long clips use a pseudo-reference.** Without VAD, Whisper also hallucinated in speech-free stretches,
  including in the clean pseudo-reference.

### 7.5 About the data

- **Synthetic mixtures.** Every noisy file is clean speech plus recorded noise, added digitally. There is no
  reverberation, no Lombard effect and no real microphone chain.
- **Few speakers.** VoiceBank+DEMAND has only 2 speakers.
- **The intervals understate uncertainty.** The bootstrap resamples files, not speakers, and in the re-mix
  "all" rows each utterance appears three times.
- **SNR labels are not comparable across sets** ([2.4](#24-data)). The 0 dB re-mix is about 1.5 dB in
  VoiceBank's terms.
- **Other recognisers may differ:** other Whisper sizes or VAD settings, browser Vosk builds, cloud ASR. The
  Vosk used here is the Python build of the same Kaldi model a browser runs, not the WebAssembly build.

### 7.6 Timings come from a shared, busy machine

Other jobs were running during the benchmarks (load average 5–16 on 24 threads). Medians of 5 runs are
reported, not best cases. Run-to-run medians vary by up to 25–60% on some rows (for example, qint8 in Node
ranged from 5.63 to 9.55 ms). Chrome was headless, and its load times were measured against a localhost
server, so they include no network time.

### 7.7 Not tested

- **Firefox, Safari and mobile browsers or devices.** All browser numbers are from headless Chrome 158 on
  Linux.
- **The microphone helper's fallback downsampler** (for browsers that cannot open a 16 kHz audio context).
- **Device capture and playback buffering** in the latency budget.
- **JS heap and process memory in Chrome workers.**
- **More than one stream at a time.**
- **An FFT in place of the direct DFT.** The 35–40% figure in [4.3](#43-dsp-vs-model-and-the-fft-question)
  is an estimate.

### 7.8 Where the earlier write-ups and the JSON disagree

Earlier drafts of `bench/RESULTS.md` and `eval/RESULTS.md` said the following; both files now follow the JSON, as this report does.

| statement | in | the JSON shows |
|---|---|---|
| Python fp32, JS fp32 and JS qint8 means agree "to within 0.02 PESQ, 0.001 STOI/ESTOI and 0.01 dB SI-SNR" on every SNR band | `eval/RESULTS.md` | true except SI-SNR: the spread reaches 0.011 dB (VoiceBank+DEMAND, 17.5 dB). By noise scene it reaches 0.027 PESQ and 0.063 dB SI-SNR. |
| JS and Python `enhance()` PESQ means "agree to within 0.01" | `eval/RESULTS.md` | up to 0.014 (VoiceBank+DEMAND, 17.5 dB: 2.83 against 2.85 as printed) |
| "Above about 7.5 dB, STOI and ESTOI go down after denoising" (VoiceBank+DEMAND) | `eval/RESULTS.md` | STOI is unchanged at 7.5 dB and goes down at 12.5 and 17.5 dB. ESTOI goes up at 12.5 dB (0.827 → 0.837) and down only at 17.5 dB. |
| On English, denoised audio was "worse 3–6 times as often as better" (Whisper) | `eval/RESULTS.md` | 9 against 4 (2.3×) and 11 against 2 (5.5×) |
| "Four threads are slower" | `bench/RESULTS.md` | only at T = 1, T = 10 and qint8. At T = 2 and T = 4, four threads were faster than one (1.29 against 1.82 ms; 2.19 against 2.44 ms). |
| `src/*.js` is 12,431 bytes (3 files) | `bench/RESULTS.md`, `sizes.json` | measured before `src/` grew to 8 files; `npm pack` now reports 19 files, 2.5 MB packed |

Some figures in the earlier write-ups are not stored in any JSON:

- the 53–65 dB sample-level match with Ceva's files;
- a 4-clip self-correlation check of `enhance()`;
- the 85.5 / 58.7 dB demo-page comparison in the README.

They are quoted here with their source where used.

## 8. How to reproduce

You need the models in `models/` and the fixture in `fixtures/`; see the README section "Models", or run
`scripts/export_model.py`.

**Parity tests** (16 tests; the six that need models and fixtures are skipped without them):

```sh
npm install
npm test
npm run check-models      # model files against the sha256 in models/dpdfnet.json
```

**Benchmarks** (from `bench/README.md`). Close heavy programs first: the numbers are wall-clock.

```sh
cd bench && npm install          # onnxruntime-web 1.31.1, playwright-core 1.65.1 (local to bench/)
cd ..
node bench/run-node.mjs   --reps 5     # -> bench/results/node.json   (about 3 min; without --reps it does 3)
node bench/run-chrome.mjs --reps 5     # -> bench/results/chrome.json  (about 8 min, needs Google Chrome installed)
node bench/sizes.mjs                   # -> bench/results/sizes.json   (brotli -11 of the 15 MB wasm takes ~1 min)
node bench/summarize.mjs               # prints the markdown tables used in RESULTS.md
```

**Evaluation** (from `eval/README.md`).

- **Disk:** about 7 GB free at the peak.
- **Time:** about 1.5 h on 6 cores.
- **Data:** `eval/DATA.md` lists the sources and how to download the ASR models.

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

- **Threads.** Each evaluation process uses one thread.
- **Resuming.** Steps 1, 2 and 4 resume where they stopped.
- **The tables alone.** `eval/report.py` needs only `eval/results/` and
  `eval/data/whisper_english_spelling.json`, so the tables in this report can be regenerated without
  re-running anything else. The spelling map is not in git. `fetch_data.py` downloads it along with all the
  data, or you can fetch it on its own:
  `curl --create-dirs -o eval/data/whisper_english_spelling.json https://raw.githubusercontent.com/openai/whisper/v20240930/whisper/normalizers/english.json`.

## 9. Credits and licences

**The model and the code this project builds on:**

- **DPDFNet**, the model architecture and pretrained weights, by Ceva, Inc. (Daniel Rika, Nino Sapir, Ido
  Gus): [ceva-ip/DPDFNet](https://github.com/ceva-ip/DPDFNet), Apache-2.0. The paper is "DPDFNet: Boosting
  DeepFilterNet2 via Dual-Path RNN" (2025).
- **fast-dpdfnet**, the streaming export and runtime ported here, by Suyash Singh:
  [suyash-singh101/fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet), Apache-2.0.
- **DeepFilterNet2**, which DPDFNet builds on, by Hendrik Schröter et al.:
  [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), MIT or Apache-2.0.
- **sherpa-onnx** (k2-fsa), whose release hosts the checkpoint the export starts from. Apache-2.0.
- **onnxruntime-web and onnxruntime** (Microsoft), the runtimes. MIT.

**Evaluation data and models.** These were used for measurement. No audio and no model from this list is
redistributed. The result files do contain text:

- `eval/results/asr_vosk_vbd*.json` and `asr_whisper_vbd*.json` include the VoiceBank+DEMAND transcripts.
- `asr_*.json` and `warm_start_vbd.json` include the recognisers' transcripts of the audio.

| | by | licence |
|---|---|---|
| DPDFNet evaluation set (`Ceva-IP/DPDFNet_EvalSet`) | Ceva, Inc. | Apache-2.0 |
| VoiceBank+DEMAND (noisy speech database) | C. Valentini-Botinhao, University of Edinburgh | CC BY 4.0 |
| Re-mixed VoiceBank+DEMAND (derived in `eval/fetch_data.py`) | from the above | CC BY 4.0 |
| Whisper English spelling map | OpenAI | MIT |
| Vosk `vosk-model-small-en-us-0.15` | Alpha Cephei | Apache-2.0 |
| faster-whisper small (CTranslate2 conversion of Whisper small) | Systran; OpenAI | MIT |

VoiceBank+DEMAND attribution, in the form DataShare recommends: Valentini-Botinhao, Cassia. (2017). *Noisy
speech database for training speech enhancement algorithms and TTS models, 2016* [sound]. University of
Edinburgh. School of Informatics. Centre for Speech Technology Research (CSTR).
<https://doi.org/10.7488/ds/2117>. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Changes made here:

- the audio was resampled from 48 to 16 kHz;
- the re-mix rescales each file's noise to 0, 5 and 10 dB;
- the transcripts are copied into the result files as published, with surrounding whitespace trimmed.

The metric and recognition libraries (pesq, pystoi, jiwer, vosk, faster-whisper) were installed into
separate environments and are not part of this repository.

dpdfnet-web itself is Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
