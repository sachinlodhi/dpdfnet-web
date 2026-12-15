# Benchmark results

All numbers measured 2026-12-14 with the scripts in this folder; raw data in `results/*.json`.

## Machine and versions

| | |
|---|---|
| CPU | AMD Ryzen AI 9 HX 370 w/ Radeon 890M, 24 logical cores (laptop part) |
| RAM / OS | 29.9 GB / Linux 7.0.0-48-generic (Ubuntu 26.04) |
| Node | v22.22.1 |
| Chrome | 158.0.8127.36, headless, `channel: 'chrome'`, fresh temp profile per launch |
| onnxruntime-web | 1.31.1, WASM backend, `graphOptimizationLevel: 'all'` |
| playwright-core | 1.65.1 |
| Load | **Shared machine, not quiet**: load average 5-16 on 24 threads while measuring (other jobs were running). Expect noise; ranges are given. |

Method: audio is the 8.9 s fixture `fixtures/in.f32` looped; model state carries on across chunks. Each run = fresh process
(Node) or fresh browser (Chrome), 60 warm-up chunks (discarded) then 1500 / 1000 / 600 / 400 timed chunks for T = 1 / 2 / 4 / 10
(every row is at least 300). Per-chunk time is `performance.now()` around `prepareStep`, the model call (build input tensors +
`session.run` + read outputs) and `finishStep`. The table shows the median over 5 runs of each run's median, with the range of
run medians in brackets; p95 is the median of the runs' p95. RTF (real-time factor) = ms per chunk / chunk length in ms.
Chrome's `performance.now()` is rounded to 0.1 ms in a plain page (5 us when cross-origin isolated), so plain-Chrome values are 0.1 ms-quantised.

## Speed, 1 thread, per chunk

fp32 handles any T; the qint8 model is fixed at T = 10. "DSP" = `prepareStep` + `finishStep` (STFT, features, inverse DFT, overlap-add);
"model" = everything around `session.run`. Per stage medians; DSP share is of the mean total.

| setup | model | T | median ms/chunk (range of run medians) | p95 ms | RTF | model ms | DSP ms | DSP share | prepare / finish ms |
|---|---|---|---|---|---|---|---|---|---|
| Node | fp32 | 1 | 0.90 (0.83-1.27) | 1.74 | 0.090 | 0.67 | 0.23 | 24% | 0.11 / 0.11 |
| Node | fp32 | 2 | 1.39 (1.28-1.42) | 2.29 | 0.070 | 0.95 | 0.44 | 31% | 0.22 / 0.21 |
| Node | fp32 | 4 | 2.52 (2.42-2.64) | 3.63 | 0.063 | 1.64 | 0.87 | 35% | 0.44 / 0.43 |
| Node | fp32 | 10 | 5.30 (5.20-6.89) | 8.01 | 0.053 | 3.13 | 2.16 | 41% | 1.09 / 1.06 |
| Node | qint8 | 10 | 7.44 (5.63-9.55) | 10.18 | 0.074 | 4.85 | 2.54 | 38% | 1.22 / 1.21 |
| Chrome worker | fp32 | 1 | 1.00 (0.90-1.80) | 1.90 | 0.100 | 0.80 | 0.30 | 24% | 0.10 / 0.10 |
| Chrome worker | fp32 | 2 | 1.40 (1.20-1.50) | 2.40 | 0.070 | 0.90 | 0.50 | 32% | 0.20 / 0.20 |
| Chrome worker | fp32 | 4 | 2.50 (2.30-4.30) | 4.00 | 0.063 | 1.60 | 0.90 | 36% | 0.50 / 0.50 |
| Chrome worker | fp32 | 10 | 5.00 (5.00-5.40) | 7.10 | 0.050 | 2.90 | 2.20 | 43% | 1.10 / 1.10 |
| Chrome worker | qint8 | 10 | 6.00 (5.70-6.80) | 8.50 | 0.060 | 3.80 | 2.20 | 36% | 1.10 / 1.10 |

(Plain, non-isolated page, 1 thread. A cross-origin-isolated page with 1 thread gives the same numbers within noise: 0.95 / 1.82 / 2.44 / 5.11 ms fp32 T = 1/2/4/10, 5.82 ms qint8.)

### Threads (Chrome, cross-origin isolated, `numThreads` 1 / 2 / 4, one stream), median ms per chunk

| model | T | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| fp32 | 1 | 0.95 | 0.89 | 1.13 |
| fp32 | 2 | 1.82 | 1.62 | 1.29 |
| fp32 | 4 | 2.44 | 1.95 | 2.19 |
| fp32 | 10 | 5.11 | 4.43 | 6.23 (3.60-6.53) |
| qint8 | 10 | 5.82 | 5.47 | 7.11 |

In Node, fp32 T = 10: 1 thread 5.30 ms, 2 threads 6.48 ms, 4 threads 9.39 ms (one run each).

**Verdict: threads do not help a single stream enough to be worth it.** Two threads at best trim the model part (T = 10: 2.9 ms to 2.2 ms), the
DSP part stays on one thread, and the end gain is at most about 10-20% with run-to-run spread as large as the gain; four threads were slower at T = 1, T = 10 and with qint8, and faster at T = 2 and T = 4
(thread hand-off costs more than the tiny layers gain). Meanwhile they cost an extra core or more of CPU and require COOP/COEP headers.
Keep `numThreads = 1`. (Several streams in parallel would scale across workers, not threads.)

## DSP vs model, and the FFT question

The JS signal processing is 24% (T = 1) to 43% (T = 10) of the per-chunk time: about 0.22 ms per 10 ms frame (0.11 ms forward, 0.11 ms inverse),
2.2 ms of the 5.0-5.3 ms per 100 ms chunk, or about 2.2% of one core per live stream. By operation count the direct 320-point DFT is
~97% of that (2 x 161 x 320 complex multiply-adds per frame, versus ~5 k for the ERB filterbank).

**Recommendation: yes, replace it with an FFT, but it is an optimisation, not a blocker.** A true 320-point real FFT (mixed radix 5 x 64; a zero-padded power-of-two FFT is not equivalent) should cut DSP by roughly 10x, taking T = 10 from about
5.2 to about 3.2 ms per chunk (-35 to -40%, from ~5.2% to ~3.2% of a core per stream; -20-25% at T = 1). This is an estimate from operation
counts and the measured split, not a measured FFT. Latency is not affected (compute is already 2% of the chunk). The output must stay
numerically the same as numpy's (parity today is 121 dB for fp32), so re-run the parity test after the change. Worth doing before
targeting phones or several concurrent streams.

## Session load time (create), ms

| where | model | cold (median, range) | warm / hot (median, range) |
|---|---|---|---|
| Node: cold = fresh process, includes WASM compile; hot = later `create` in same process | fp32 | 294 (222-385) | 49 (31-89) |
| Node | qint8 | 645 (471-713) | 241 (204-620) |
| Chrome worker, cold = new browser, empty cache (7 launches) | fp32 | 260 (231-320) | |
| Chrome worker, warm = 2nd worker, HTTP cache filled | fp32 | | 295 (262-317) |
| Chrome worker, hot = repeat `create` in one worker | fp32 | | 39 (25-59) |
| Chrome worker, cold | qint8 | 541 (450-627) | |
| Chrome worker, warm | qint8 | | 577 (520-608) |
| Chrome worker, hot | qint8 | | 205 (179-355) |

Cold in Chrome also had: import of the ort JS ~10 ms, fetch of model + json from localhost 17-35 ms (loopback, so real network time is on top: 8.7 MB raw / 8.0 MB gzip for fp32, 3.1 / 2.4 MB for qint8, plus the 3.8 MB gzip wasm).

Observations: the HTTP cache did not make `create` faster, because the time is WASM compile/instantiate plus graph optimisation, not download (no compiled-code cache survives across workers here). **The qint8 model loads about twice as slowly as fp32** (graph optimisation of the quantised ops), even though it is smaller. Once the runtime is warm, fp32 re-creates in ~40-50 ms.

## Sizes (bytes; gzip = level 9; brotli = quality 11)

| file | raw | gzip | brotli |
|---|---|---|---|
| `dpdfnet_bt_fp32.onnx` | 8,674,765 (8.3 MiB) | 7,994,245 | 7,911,784 |
| `dpdfnet_bt_t10_qint8.onnx` | 3,066,531 (2.9 MiB) | 2,427,458 | 2,371,555 |
| `dpdfnet.json` | 31,904 | 2,140 | 1,666 |
| `ort-wasm-simd-threaded.wasm` (the one loaded, Node and Chrome) | 14,848,852 (14.2 MiB) | 3,792,479 | 2,449,236 |
| `ort-wasm-simd-threaded.mjs` (emscripten glue, loaded by ort) | 24,738 | 9,159 | 8,138 |
| `ort.wasm.min.mjs` (ort JS API, `onnxruntime-web/wasm` entry) | 53,725 | 17,161 | 15,409 |
| `src/*.js` (the 3 files present when this ran: core 6,513, worker 3,526, createDenoiser 2,392; `src/` now has 8, see `npm pack`) | 12,431 | 4,763 | 4,235 |

fp32 does not gzip (8.0 of 8.7 MB). For comparison, the other runtime builds in the same package are far bigger (jsep 29.5 MB, asyncify 28.7 MB, jspi 17.9 MB), so use the plain `onnxruntime-web/wasm` entry.
Total first-visit download, gzip: fp32 about 11.8 MB runtime + model (8.0 + 3.8), qint8 about 6.2 MB (2.4 + 3.8). Re-run `bench/sizes.mjs` for the current `src/` size.

## Memory

| where | model | WASM heap after create | JS heap | note |
|---|---|---|---|---|
| Node | fp32 | 33.3 MB | 6.5 MB used (+24 MB external buffers) | process RSS +116 MB when creating (includes the 14.8 MB wasm module), 238 MB total after 460 chunks |
| Node | qint8 | 23.1 MB | 6.5 MB used | RSS +138 MB |
| Chrome worker | fp32 | 33.3 MB | not measurable (`performance.memory` is absent in workers) | |
| Chrome worker | qint8 | 23.1 MB | not measurable | |

The WASM heap does not grow while running (33.3 MB after 460 chunks, same as after create). The heap was read from the `WebAssembly.Memory` objects created by the runtime.

## Latency budget (live mic)

Measured, not assumed: the whitened cross-correlation of the model output against its input peaks at **800 samples = 50 ms**, for fp32 T = 10, fp32 T = 1 and qint8 T = 10, in all but one silent 1-second window (peak 800 in 7 of 8 windows). This is the delay of the output *stream* relative to the input stream with `denoiseChunk` (output sample i is the denoised input sample i - 800).

Of those 800 samples, 160 (10 ms) are the STFT and overlap-add (a pass-through model in `test/stream.test.mjs` comes out exactly 160 samples late) and 640 (40 ms) are inside the model. fast-dpdfnet's `enhance()` trims 320 samples (`[320 : 320 + len]`), so its output still lags its input by 480 samples: its "exact lookahead delay compensation" leaves 30 ms uncompensated. (Method: `bench/node-child.mjs` mode `delay`, cross-checked against the Python package's `enhance()` and `process_chunk` outputs on the same fixture: enhance vs input 480, stream output vs input 800, stream output vs enhance 320.) Anyone writing alignment code or a delay claim should use 800 samples.

Added delay for a live mic = stream delay (50 ms) + wait for the chunk to fill (T x 10 ms, worst case for the first sample of a chunk, which has to be held back so playback is gap-free) + compute (median above):

| T | chunk | stream delay | chunk wait | compute (Chrome median) | end-to-end added |
|---|---|---|---|---|---|
| 1 | 10 ms | 50 ms | 10 ms | 1.0 ms | about 61 ms |
| 4 | 40 ms | 50 ms | 40 ms | 2.5 ms | about 93 ms |
| 10 | 100 ms | 50 ms | 100 ms | 5.0 ms | about 155 ms |

Capture buffering of the audio device and the playback buffer come on top of this and are not measured here. Compute is never the limiting part: T = 1 uses 10% of the real-time budget, T = 10 5%. The p95 chunk (T = 1: 1.9 ms) is also far inside its 10 ms deadline. The qint8 model only exists for T = 10, so it implies the 155 ms row.

## What the numbers mean

- One live 16 kHz stream costs about **5% of one core at T = 10 (about 10% at T = 1)** on this Ryzen AI 9 HX 370, in a Web Worker, WASM, single thread, equal in Node and Chrome (Chrome within 0-20% of Node, mostly noise). Cheap enough for any recent laptop; phones untested.
- The int8 model is **not faster** in WASM here (6.0 vs 5.0 ms in Chrome, 7.4 vs 5.3 in Node) and loads twice as slowly; its benefit is download size (2.4 vs 8.0 MB gzip) and a smaller heap (23 vs 33 MB). Its agreement with the Python reference is lower (61.5 dB on the fixture, against 121 dB for fp32), and so is its own match to fp32 (53 dB median); quality scores differ by at most 0.02 PESQ (REPORT.md).
- Threads: no. FFT: yes, as a cheap CPU saving (about 35-40% off).
- First load is about 0.3 s (fp32) to 0.55 s (qint8) after the files are downloaded, then reusing a worker re-creates in 40-200 ms.

## Caveats

- The machine was shared and busy; run-to-run medians vary by up to 25-60% on some rows (see ranges). Medians of 5 runs are reported, not best-case.
- Chrome was headless, and load time was measured against a localhost server (no network latency). Mobile, Safari and Firefox were not measured.
- JS heap in Chrome workers and process-level memory in Chrome were not measurable with the tools used.
