// The denoiser off the main thread: a module worker holding one stream. createDenoiser.js
// starts it and speaks this protocol; use it directly only to build the worker yourself.
// Messages in:
//   { type: 'init', infoUrl, modelUrl, variant, wasmPaths, numThreads, ortUrl }   URLs absolute
//   { type: 'audio', pcm }            16 kHz mono Float32Array, any length
//   { type: 'reset', generation }     start a new stream (drops queued audio)
// Messages out:
//   { type: 'ready', chunk, loadMs, threads }
//   { type: 'audio', pcm, ms, generation }   `chunk` samples, 50 ms behind the input
//   { type: 'error', message }
import { modelEntry, openModel } from './model.js';
import { createStream } from './stream.js';

// A bundler resolves the literal specifier and builds the runtime into this worker. A page
// without a bundler cannot (its import map does not reach workers), so createDenoiser hands
// over the runtime's URL as `ortUrl` instead.
const loadOrt = (ortUrl) => (ortUrl ? import(/* @vite-ignore */ /* webpackIgnore: true */ ortUrl) : import('onnxruntime-web/wasm'));

let opened = null; // resolves to the stream once the model is loaded
let generation = 0;

const fail = (e) => postMessage({ type: 'error', message: String(e?.message ?? e) });

async function fetchOk(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    return res;
}

async function open({ infoUrl, modelUrl, variant, wasmPaths, numThreads, ortUrl }) {
    const t0 = performance.now();
    const ort = await loadOrt(ortUrl);
    // Threads need shared memory, which only a cross-origin isolated page has.
    const threads = self.crossOriginIsolated ? numThreads : 1;
    ort.env.wasm.numThreads = threads;
    if (wasmPaths) ort.env.wasm.wasmPaths = wasmPaths;
    const info = await (await fetchOk(infoUrl)).json();
    const entry = modelEntry(info, variant);
    const bytes = new Uint8Array(await (await fetchOk(modelUrl ?? new URL(entry.file, infoUrl))).arrayBuffer());
    const { run, chunk } = await openModel(ort, entry, bytes);
    const stream = createStream(info, run, {
        chunk,
        onAudio: (pcm, ms) => postMessage({ type: 'audio', pcm, ms, generation }, [pcm.buffer]),
    });
    postMessage({ type: 'ready', chunk, loadMs: Math.round(performance.now() - t0), threads });
    return stream;
}

// Audio and resets wait for the model in arrival order, so nothing is dropped or reordered.
onmessage = ({ data }) => {
    if (data.type === 'init') {
        opened = open(data);
        opened.catch(fail);
    } else if (data.type === 'audio') {
        opened?.then((stream) => stream.push(data.pcm).catch(fail), () => {});
    } else if (data.type === 'reset') {
        opened?.then((stream) => {
            stream.reset();
            generation = data.generation;
        }, () => {});
    }
};
