# Changelog

## 0.1.0 (unreleased)

First release.

- `dpdfnet-web/core`: fast-dpdfnet's streaming DPDFNet signal path ported to JavaScript. It takes one stream
  of 16 kHz mono audio in 10 ms frames, with a 50 ms delay (`DELAY_SAMPLES` = 800). The model call is passed
  in. On the parity fixture it matches the Python reference to 4.68e-6 (fp32, 121.4 dB) and 61.5 dB (8-bit).
  Over the 3,377 evaluation files, the worst cases are 6.9e-6 (110 dB) and 49 dB.
- `dpdfnet-web`: `createDenoiser()` runs the model in a module worker on onnxruntime-web 1.31.1 (WebAssembly,
  1 thread by default). It provides `ready`, `push`, `reset`, `close` and `timing`.
  - The model file is checked against its sha256 before loading.
  - Model, settings and wasm URLs can be overridden.
  - It works with Vite 8 out of the box, with Vite 7 after two config lines, and on plain pages through an
    import map.
- `dpdfnet-web/mic`: `startMicDenoiser()` takes microphone audio, through an AudioWorklet, to the denoiser.
- `dpdfnet-web/node`: `denoiseArray()` and `denoiseFile()` clean whole recordings in Node and return output
  aligned with the input.
- The 8-bit model (3.1 MB) and `dpdfnet.json` ship in the package.
- `scripts/export_model.py` reproduces the model files byte for byte from a pinned upstream checkpoint.
  `npm run check-models` verifies them against `dpdfnet.json`, and runs before `npm publish`.
- Demo page with no build step: file A/B, 8 s microphone recording, and timing.
