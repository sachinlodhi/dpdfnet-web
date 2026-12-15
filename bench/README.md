# bench

Speed, latency, load-time, size and memory measurements for the browser/Node denoiser. Nothing here
uses `src/createDenoiser.js`; the scripts wrap `src/dpdfnetCore.js` and onnxruntime-web directly.

```sh
cd bench && npm install          # onnxruntime-web 1.31.1, playwright-core 1.65.1 (local to bench/)
cd ..
node bench/run-node.mjs   [--reps 5]   # -> bench/results/node.json   (about 3 min)
node bench/run-chrome.mjs [--reps 5]   # -> bench/results/chrome.json  (about 8 min, needs Google Chrome installed)
node bench/sizes.mjs                   # -> bench/results/sizes.json   (brotli -11 of the 15 MB wasm takes ~1 min)
node bench/summarize.mjs               # prints the markdown tables used in RESULTS.md
```

Needs `models/` and `fixtures/in.f32` (see the repo README). Close heavy programs first: the numbers
are wall-clock and the scripts record the load average at start and end.

- `harness.js` - shared by Node and the browser: times `prepareStep`, the model call and `finishStep` for every chunk.
- `node-child.mjs` - one measurement in a fresh Node process (so "cold" is cold); `run-node.mjs` spawns it.
- `chrome-page.html`, `chrome-worker.js` - the page and the module worker that runs inference.
- `run-chrome.mjs` - starts two static servers on free ports from 8500 (one plain, one with COOP/COEP so the page is
  cross-origin isolated), drives headless Chrome (`channel: 'chrome'`, a fresh temporary profile for every launch),
  and stops both servers and the browser at the end.
