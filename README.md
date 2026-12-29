# dpdfnet-web

Real-time speech denoising in the browser and in Node. This is a JavaScript port of
[fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet)'s streaming DPDFNet runtime. It runs on
[onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web) (WebAssembly, CPU) inside a Web Worker.

It takes 16 kHz mono audio in pieces of any length and returns cleaned 16 kHz mono audio, 100 ms at a time.
On the laptop CPU used for the benchmarks, one stream costs about 5 to 6 ms of one core per 100 ms of audio in
Chrome. Audio never leaves the page.

**[Try it in your browser](https://sachinlodhi.github.io/dpdfnet-web/demo/):** talk into your microphone and hear
it cleaned live, or drop in an audio file or pick a noisy sample and hear the original and the cleaned audio side
by side.

> **Unofficial.** This project is not affiliated with or endorsed by Ceva, Inc. (the authors of DPDFNet)
> or by the author of fast-dpdfnet. It ports their Apache-2.0 work; see [NOTICE](NOTICE).

| | 8-bit model (`qint8`, the default) | full precision (`fp32`) |
|---|---|---|
| time per 100 ms of audio, Chrome 158 worker, 1 thread | 6.0 ms (6% of one core) | 5.0 ms (5% of one core) |
| the same in Node 22 | 7.4 ms | 5.3 ms |
| model file, raw / gzip | 3.1 / 2.4 MB | 8.7 / 8.0 MB |
| session create in Chrome, cold (download not included) | 0.54 s | 0.26 s |
| match with fast-dpdfnet in Python over 3,377 files, worst / median SNR | 49 / 68 dB | 110 / 134 dB |
| PESQ-WB on 81 noisy clips from Ceva's evaluation set (noisy input: 1.31) | 3.04 | 3.06 |

- **Runtime.** Both models need onnxruntime-web's WebAssembly runtime, 14.8 MB (3.8 MB gzip), downloaded once.
- **Delay.** The output is 50 ms (800 samples) behind the input.
- **Machine.** The numbers were measured on an AMD Ryzen AI 9 HX 370 laptop that was running other jobs.

The full measurements, with ranges, are in [REPORT.md](REPORT.md).

## Listen

Noisy speech at 5 dB SNR, before and after the default 8-bit model. Each video plays the noisy clip, then
the cleaned one.

**English, street noise**

https://github.com/user-attachments/assets/268e5d6b-6dd4-46fa-af7a-00ef4d7f28e9

**Hindi, restaurant noise**

https://github.com/user-attachments/assets/c48dd5b3-2a09-42eb-9879-8589e75a6a8d

**Spanish, car noise**

https://github.com/user-attachments/assets/70344a1e-8179-4690-8358-e1451f8f89c2

**French, train noise**

https://github.com/user-attachments/assets/c81b8df8-da82-4e05-923f-e53ebb798449

All eight samples, as WAV files:

| | before | after |
|---|---|---|
| English, street | [noisy](samples/english-street-noisy.wav) | [denoised](samples/english-street-denoised.wav) |
| English, restaurant | [noisy](samples/english-restaurant-noisy.wav) | [denoised](samples/english-restaurant-denoised.wav) |
| Hindi, street | [noisy](samples/hindi-street-noisy.wav) | [denoised](samples/hindi-street-denoised.wav) |
| Hindi, restaurant | [noisy](samples/hindi-restaurant-noisy.wav) | [denoised](samples/hindi-restaurant-denoised.wav) |
| French, street | [noisy](samples/french-street-noisy.wav) | [denoised](samples/french-street-denoised.wav) |
| Spanish, restaurant | [noisy](samples/spanish-restaurant-noisy.wav) | [denoised](samples/spanish-restaurant-denoised.wav) |
| Spanish, car | [noisy](samples/spanish-car-noisy.wav) | [denoised](samples/spanish-car-denoised.wav) |
| French, train | [noisy](samples/french-train-noisy.wav) | [denoised](samples/french-train-denoised.wav) |

The [listening page](https://sachinlodhi.github.io/dpdfnet-web/samples/) plays them all in the browser.
[samples/README.md](samples/README.md) says where they come from and how they were picked: French and Spanish
are real noisy recordings from Ceva's evaluation set; English and Hindi are FLEURS sentences mixed with the
same noise.

## Install

dpdfnet-web is **not on npm yet**, so `npm install dpdfnet-web` will not find it. If a package with that name
shows up on npm before this section changes, it is not this project. Install from GitHub instead:

```sh
npm install github:sachinlodhi/dpdfnet-web
```

This also installs `onnxruntime-web` 1.31.1 and the settings file `dpdfnet.json`, but no model: the `.onnx`
files are kept out of git. Download the 8-bit model (3.1 MB) from the demo site:

```sh
curl -LO https://sachinlodhi.github.io/dpdfnet-web/models/dpdfnet_bt_t10_qint8.onnx
```

Until the package is on npm, every example below needs one extra option pointing at that file:

```js
// Browser: serve the file with your app
createDenoiser({ modelUrl: '/dpdfnet_bt_t10_qint8.onnx', onAudio });

// Node
await denoiseFile('noisy.wav', { out: 'clean.wav', modelPath: 'dpdfnet_bt_t10_qint8.onnx' });
```

The file is checked against the sha256 in `dpdfnet.json` before it is loaded, so a wrong download fails with a
clear error. Both lines were tested on a fresh install from GitHub, in Chrome and in Node 22. The full-precision
model (8.7 MB) is not hosted anywhere; [Models](#models) shows how to build it.

## Browser

```js
import { createDenoiser } from 'dpdfnet-web';

const denoiser = createDenoiser({
  onAudio: (clean) => output.push(clean), // Float32Array, 16 kHz mono, 100 ms pieces
});
await denoiser.ready;   // rejects if the runtime or the model cannot load
denoiser.push(pcm16k);  // any length, as it arrives
denoiser.reset();       // start a new stream, for example the next recording
denoiser.close();
```

The output lags the input by **50 ms (800 samples)**. If you need the output aligned with the input, drop the
first `DELAY_SAMPLES` samples (exported from `dpdfnet-web/core`).

Cleaned audio comes out in whole 100 ms pieces. The last partial piece and the final 50 ms therefore stay inside the
denoiser until more audio arrives. To clean a complete recording, follow it with `DELAY_SAMPLES` zeros plus enough
zeros to fill the last piece, as `demo/demo.js` does. In Node, `denoiseFile` and `denoiseArray` do this for you.

### Microphone

```js
import { startMicDenoiser } from 'dpdfnet-web/mic';

const mic = await startMicDenoiser({ onAudio: (clean) => send(clean) });
// ...
await mic.stop();
```

This opens the microphone with the browser's own noise suppression turned off. An AudioWorklet cuts the input
into 100 ms pieces at 16 kHz and feeds the denoiser. The latency is the 100 ms piece being gathered, plus the
50 ms delay, plus a few milliseconds of processing.

### Options

`createDenoiser(options)`; every option is optional.

| option | default | |
|---|---|---|
| `variant` | `'qint8'` | `'qint8'` (8-bit) or `'fp32'` |
| `infoUrl` | the package's `models/dpdfnet.json` | settings file written by the export |
| `modelUrl` | the packaged 8-bit model, or the variant's file next to `infoUrl` | the `.onnx` file |
| `wasmPaths` | the runtime finds its `.wasm` next to itself | passed to onnxruntime-web's `env.wasm.wasmPaths` |
| `ortUrl` | read from the page's import map | URL of `onnxruntime-web/dist/ort.wasm.bundle.min.mjs`; only needed without a bundler or an import map |
| `numThreads` | `1` | more threads need a cross-origin isolated page and gave one stream no consistent speed-up |
| `worker` | started for you | a `Worker` you built from `dpdfnet-web/worker` |
| `onAudio(pcm)` | | cleaned audio, in order |
| `onError(err)` | | loading or processing failed |

`ready` resolves to `{ chunk, loadMs, threads }`. `timing` holds `{ chunks, totalMs, maxMs }` and is updated
as chunks are cleaned. The model file is checked against the sha256 in `dpdfnet.json` before it is loaded, so a
wrong or missing file fails with a clear error rather than inside the runtime.

### With Vite

- **Vite 8** needs no configuration. In both `vite` dev and `vite build`, the worker, the runtime's `.wasm`,
  `dpdfnet.json` and the 8-bit model are picked up and copied into the build.
- **Vite 7** needs two lines:

  ```js
  // vite.config.js
  export default {
    optimizeDeps: { exclude: ['dpdfnet-web'] }, // keep the worker next to the module that starts it
    worker: { format: 'es' },                   // the worker loads the runtime with a dynamic import
  };
  ```

Both setups were checked end to end, in dev and in a production build, by loading the model in headless Chrome
and cleaning audio. Those checks had the 8-bit model inside the package. An install from GitHub has none, so
there pass `modelUrl` as shown in [Install](#install). Other bundlers have not been tested. If a bundler does not copy the files, import their URLs
yourself and pass them in. This was also checked on Vite 8:

```js
import infoUrl from 'dpdfnet-web/models/dpdfnet.json?url';
import modelUrl from 'dpdfnet-web/models/dpdfnet_bt_t10_qint8.onnx?url';
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';

createDenoiser({ infoUrl, modelUrl, wasmPaths: { wasm: wasmUrl }, onAudio });
```

### Without a bundler (plain script tags)

Serve the package from your own origin, because a page can only start a worker from its own origin. Then map the
runtime with an import map:

```html
<script type="importmap">
  { "imports": { "onnxruntime-web/wasm": "/node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs" } }
</script>
<script type="module">
  import { createDenoiser } from '/node_modules/dpdfnet-web/src/createDenoiser.js';
  const denoiser = createDenoiser({ onAudio: (clean) => console.log(clean.length) });
</script>
```

The page itself never loads the runtime; the worker does. Module workers do not see the page's import map, so
`createDenoiser` resolves `onnxruntime-web/wasm` through the map on the page (`import.meta.resolve`) and passes
the URL to the worker. Without an import map, pass that URL as `ortUrl`. The demo in `demo/` works this way.

## Node

```js
import { denoiseFile, denoiseArray } from 'dpdfnet-web/node';

await denoiseFile('noisy.wav', { out: 'clean.wav' }); // 16 kHz WAV in, 16-bit WAV out
const clean = await denoiseArray(pcm16k);              // Float32Array in, same length out
```

Both functions use onnxruntime-web's WebAssembly build, so no native add-on is needed. They remove the 50 ms
delay, so the output lines up with the input sample for sample. `denoiseFile` reads 16, 24 or 32-bit integer
or 32-bit float WAV files and mixes the channels to mono. It rejects any sample rate other than 16 kHz; resample
first, for example with `ffmpeg -i in.wav -ar 16000 -ac 1 out.wav`. The options are `variant`, `infoPath` and
`modelPath`.

## The core, with your own runtime

`dpdfnet-web/core` holds the signal processing on its own: STFT, features, the inverse transform and the
overlap-add. It has no runtime dependency. You pass in the model call:

```js
import { createDenoiseState, denoiseChunk } from 'dpdfnet-web/core';

const state = createDenoiseState(info);                // info = dpdfnet.json
const clean = await denoiseChunk(state, pcm, run);      // pcm: a whole number of 160-sample frames
// run(feeds) gets { name: { data, dims } } and resolves to { outputName: Float32Array }
```

`prepareStep` and `finishStep` split the same call in two, for example to batch several streams yourself.

## Demo

```sh
npm install
npm run demo   # http://127.0.0.1:8600/demo/  (PORT=... to change the port)
```

The demo has no build step. It uses the files in `src/` and loads onnxruntime-web from `node_modules` through
an import map. Pick an audio file to hear the original and the cleaned version side by side. With the
microphone you can:

- **Listen live.** Hear yourself cleaned as you talk (use headphones), switch between the cleaned audio, the
  original and silence, and watch both as scrolling levels.
- **Record 8 seconds** and hear the original and the cleaned version side by side.

The page shows the load time and the cost per chunk. It needs the model files in `models/` (see below).
`node demo/check.mjs` drives all of it in headless Chrome on a fake microphone (its header says what it checks).

The demo page's own timings were not recorded. The table below is from `bench/`, which runs its own worker
around the same core and runtime in headless Chrome 158, on the benchmark laptop. The bench's load time covers
creating the session only. The demo's "Loaded in" also includes importing the runtime, fetching the files and
checking the sha256, so expect it to be higher.

| | 8-bit | fp32 |
|---|---|---|
| session create, new browser with an empty cache (median) | 541 ms | 260 ms |
| per 100 ms chunk, median (p95) | 6.0 (8.5) ms | 5.0 (7.1) ms |

With the microphone, cleaned audio comes out about 155 ms after it was spoken: the 100 ms piece, plus the 50 ms
delay, plus about 5 to 6 ms of processing. The audio device's own buffers come on top of that.

Live listening adds playback on top: the page keeps 60 ms queued so that uneven chunk times do not cause gaps,
and the speakers have their own delay. The page shows its estimate while it runs; in headless Chrome on the
benchmark laptop that was 256 to 283 ms for the cleaned audio, not counting the microphone's own buffering.

## Models

| file | size | where to get it | |
|---|---|---|---|
| `models/dpdfnet_bt_t10_qint8.onnx` | 3.1 MB (2.4 MB gzip) | the demo site, or the export below | 8-bit weights; exactly 100 ms per call; the default |
| `models/dpdfnet_bt_fp32.onnx` | 8.7 MB (8.0 MB gzip) | the export below | full precision; any multiple of 10 ms per call |
| `models/dpdfnet.json` | 32 KB | in git | filterbank, normalisation constants, tensor names, each file's sha256 |

To get the models:

- **The 8-bit model, from the demo site.**

  ```sh
  curl -Lo models/dpdfnet_bt_t10_qint8.onnx https://sachinlodhi.github.io/dpdfnet-web/models/dpdfnet_bt_t10_qint8.onnx
  npm run check-models
  ```

- **Both models, by exporting them yourself.** You need Python 3.10 or newer:

  ```sh
  python3 -m venv .venv
  .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
  .venv/bin/pip install "fast-dpdfnet[convert] @ git+https://github.com/suyash-singh101/fast-dpdfnet@87b4d587038bf1c64cc5473da5c1af39cd970329"
  curl -LO https://raw.githubusercontent.com/suyash-singh101/fast-dpdfnet/87b4d587038bf1c64cc5473da5c1af39cd970329/docs/audio/scenario1_voices_1_noisy.wav
  .venv/bin/python scripts/export_model.py --fixture-wav scenario1_voices_1_noisy.wav
  ```

  (`npm run export-model -- --fixture-wav ...` runs the same script with `python3`.)

The script downloads Ceva's DPDFNet baseline checkpoint from the
[sherpa-onnx release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speech-enhancement-models) and checks it
against a pinned sha256 (`debaf0e8…151a`). It then has fast-dpdfnet rebuild the checkpoint as a chunked streaming
graph, in fp32 and in 8-bit, and writes `models/` and the parity fixture in `fixtures/`. `--out DIR` writes both
folders under `DIR` instead.

The export is reproducible. On 2026-12-14 a fresh run produced byte-identical files: both `.onnx` files,
`dpdfnet.json` and the three fixture files. It used Python 3.10.20, torch 2.14.1+cpu, onnx 1.23.2,
onnxruntime 1.23.2, onnxscript 0.7.2 and numpy 2.2.6. The expected hashes are in the committed
`models/dpdfnet.json`, and `npm run check-models` compares your files with them:

```
dpdfnet_bt_fp32.onnx       a8011d2b20658be76ae9ce32c008d8c05b8864f1beb30c440be9fc9d91445fb3
dpdfnet_bt_t10_qint8.onnx  3afb0f4c6115a5da0927f2000fc6da2f990ab923cf5bd6e60706be58910ae795
```

The parity fixture is fast-dpdfnet's `docs/audio/scenario1_voices_1_noisy.wav`: 8.9 s of speech with competing
voices, sha256 `95f240ff…201a`. Without `--fixture-wav`, the script uses a synthetic signal.

## How parity was proven

`npm test` runs 16 tests with Node's built-in test runner. Ten of them need no model files. The other six run
when `models/` and `fixtures/` are present and are skipped otherwise.

- **The port against the Python reference.** fast-dpdfnet's own `process_chunk` cleaned the fixture in 100 ms
  chunks. The JavaScript core cleaned the same input through onnxruntime-web in Node.
  - fp32: on this fixture the largest difference is 4.68e-6, and the signal is 121.4 dB above the difference.
    Over all 3,377 evaluation files the worst case is 6.9e-6 (110 dB); see below.
  - qint8: 61.5 dB. The two runtimes use different 8-bit kernels (WebAssembly against native x86). That gap is
    smaller than the one between the 8-bit and fp32 models themselves (54 dB).
- **The signal path on its own.** A pass-through stand-in model makes the whole chain an exact 10 ms delay
  (within 1e-5). That pins the DFT, its inverse, the window and the overlap-add.
- **The stream logic.** Two streams kept apart, `reset()`, the way the input is split into pushes, and failure
  recovery are each checked with a stand-in model that has memory.
- **The Node helper.** It matches the reference after the 50 ms delay is removed. A float WAV and a 24-bit
  stereo WAV give exactly the same result as the array they hold.
- **The browser.** `demo/check.mjs` drives the demo in headless Chrome 158. It is not part of `npm test`,
  because it needs Chrome and `npm i --no-save playwright-core@1.65.1`.
  - The demo's cleaned file was compared with `denoiseFile` in Node, both as 16-bit WAV: fp32 85.5 dB,
    qint8 58.7 dB.
  - Cross-correlation shows the original and cleaned audio aligned to the sample, for both the file and the
    microphone.
  - `createDenoiser` was given every URL option as a page-relative path.
  - `reset()` was called while chunks were in flight; the output afterwards was identical to a fresh
    denoiser's.

## Quality and speech recognition

The evaluation covered 3,377 files. Under the same streaming protocol, the port matches fast-dpdfnet in Python:

- **fp32:** within 6.9e-6, at least 110 dB (median 134 dB).
- **8-bit:** at least 49 dB (median 68 dB).
- **Ceva's own output.** On the 27 clips where Ceva publishes output from the same model, PESQ-WB is 3.17 for
  the port and 3.16 for Ceva's files. STOI, ESTOI and SI-SNR are identical.

Noisy input → cleaned (fp32). The 8-bit model is within 0.02 PESQ of these.

| data | files | PESQ-WB | STOI | SI-SNR (dB) |
|---|---|---|---|---|
| Ceva's evaluation set: Spanish, French, German; 9 noise scenes; 0 to 10 dB | 81 (about 2 min each) | 1.31 → 3.06 | 0.828 → 0.912 | 0.33 → 13.34 |
| VoiceBank+DEMAND test set, English, 2.5 to 17.5 dB | 824 | 1.97 → 2.55 | 0.921 → 0.917 | 8.45 → 18.73 |
| the same speech re-mixed at 0, 5 and 10 dB | 2,472 | 1.69 → 2.42 | 0.903 → 0.909 | 5.00 → 17.69 |

Speech recognition, as word error rate in %. Each row is noisy → cleaned, and the change in points with its 95%
interval:

| recogniser | condition (files) | WER | change |
|---|---|---|---|
| Vosk small en-US | 0 dB re-mix (824) | 20.8 → 18.5 | −2.3 [−3.4, −1.1] |
| Vosk small en-US | 10 dB re-mix (824) | 10.4 → 11.4 | +1.0 [+0.3, +1.6] |
| Vosk small en-US | VoiceBank+DEMAND at 17.5 dB (204) | 9.8 → 12.0 | +2.1 [+0.9, +3.6] |
| Vosk small en-US | VoiceBank+DEMAND, all SNRs (824) | 12.8 → 13.0 | +0.2 [−0.5, +1.0] |
| Whisper small | VoiceBank+DEMAND, English subset (120) | 4.8 → 6.1 | +1.4 [−0.6, +3.5] |
| Whisper small | re-mix, English subset (90) | 4.5 → 5.9 | +1.3 [−1.3, +3.5] |

- **Recognition gains little.** Denoising helps a small recogniser only in heavy noise, and it does not help
  Whisper.
- **If the cleaned audio feeds a speech recogniser:**
  - give Whisper-class models the original audio;
  - put the denoiser in front of a small Kaldi-class model only when the input is known to be very noisy.

  This answers [fast-dpdfnet issue #5](https://github.com/suyash-singh101/fast-dpdfnet/issues/5) for this model.
- **Alignment matters.** fast-dpdfnet's `enhance()` compensates only 320 of the 800 samples of delay. Scored as
  returned, its output looks far worse than it is. On the long clips that is STOI 0.46 instead of 0.91, and
  SI-SNR −39 instead of +13 dB.

See [REPORT.md](REPORT.md) for every SNR band, the noise scenes, the Whisper runs on long clips, and the caveats.

## Limitations

- **16 kHz mono only.** Resample anything else first. The microphone helper does this for you.
- **One stream per worker.** For several streams, create several denoisers.
- **50 ms delay** (800 samples). 10 ms is the STFT and overlap-add, and 40 ms (4 frames) is the delay inside the
  model.
  A live microphone adds the 100 ms chunk on top.
- **100 ms chunks in the worker.** The 8-bit model takes exactly 10 frames per call. The fp32 model takes any
  number of frames through the core (`denoiseChunk`).
- **A 14.8 MB runtime.** onnxruntime-web's `.wasm` is 14.8 MB (3.8 MB gzip). It downloads once and can be
  cached.
- **The 8-bit model is not faster.** In WebAssembly it is slower than fp32 (6.0 against 5.0 ms per 100 ms chunk
  in Chrome), and it loads about twice as slowly. It is smaller to download (2.4 against 8.0 MB gzip) and uses
  less WebAssembly memory (23 against 33 MB).
- **Threads barely help.** Two threads made one stream 6 to 20% faster in Chrome, within the run-to-run spread.
  Four threads were slower with 100 ms chunks, and in Node both were slower. Threads also need a cross-origin
  isolated page.
- **CPU only.** There is no WebGPU path.
- **A secure context in the browser.** The model check uses `crypto.subtle`, which browsers provide only on
  `https://` pages and on `localhost`. On a plain `http://` address, such as a LAN IP, loading fails with
  "dpdfnet-web needs a secure context" (the microphone needs a secure page anyway).
- **A direct DFT.** The core computes the 320-point DFT directly. Signal processing is about 40% of the time per
  chunk, so an FFT is the obvious next speed-up.
- **Tested in Chrome only.** The browser code has been run in Chrome 158 only. Firefox cannot connect a
  microphone to a 16 kHz audio context, so there the microphone helper falls back to a simple averaging
  downsampler; that path is untested.

## Credits

- **DPDFNet**, the model architecture and pretrained weights, by Ceva, Inc. (Daniel Rika, Nino Sapir, Ido Gus):
  [ceva-ip/DPDFNet](https://github.com/ceva-ip/DPDFNet), Apache-2.0. The paper is *"DPDFNet: Boosting
  DeepFilterNet2 via Dual-Path RNN"* (2025).
- **fast-dpdfnet**, the streaming export and runtime this project ports, by Suyash Singh:
  [suyash-singh101/fast-dpdfnet](https://github.com/suyash-singh101/fast-dpdfnet), Apache-2.0.
- **DeepFilterNet2**, which DPDFNet builds on, by Hendrik Schröter et al.:
  [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), MIT or Apache-2.0.
- **sherpa-onnx** (k2-fsa), whose release hosts the checkpoint the export starts from. Apache-2.0.
- **onnxruntime-web** (Microsoft), the runtime. MIT.

## Licence

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). The model files are derived from Ceva's DPDFNet weights,
which are also Apache-2.0.
