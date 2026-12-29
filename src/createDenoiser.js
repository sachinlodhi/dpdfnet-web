// Main-thread handle on the denoiser worker (denoiseWorker.js): one stream per handle.
//
//   const d = createDenoiser({ onAudio: (clean) => play(clean) });
//   await d.ready;     // rejects if the runtime or the model cannot load
//   d.push(pcm16k);    // any length; clean audio arrives in 100 ms pieces, 50 ms behind
//   d.reset();         // new stream, e.g. a new recording
//   d.close();
//
// By default the model comes from this package's models/ folder, located from this file's URL.
// Written as literal `new URL(..., import.meta.url)` so bundlers copy the files into the build.
const PACKAGE_INFO = new URL('../models/dpdfnet.json', import.meta.url);
const PACKAGE_QINT8 = new URL('../models/dpdfnet_bt_t10_qint8.onnx', import.meta.url);

const absolute = (url) => (url == null ? undefined : new URL(url, globalThis.document?.baseURI ?? globalThis.location?.href).href);

function absolutePaths(wasmPaths) {
    if (wasmPaths == null || typeof wasmPaths === 'string' || wasmPaths instanceof URL) return absolute(wasmPaths);
    return Object.fromEntries(Object.entries(wasmPaths).map(([k, v]) => [k, absolute(v)]));
}

// Module workers do not see the page's import map. On a page without a bundler, tell the
// worker where the map puts the runtime; under a bundler this throws (or does not exist) and
// the worker uses the runtime built into it.
function runtimeFromImportMap() {
    try {
        return import.meta.resolve('onnxruntime-web/wasm');
    } catch {
        return undefined;
    }
}

/**
 * Start a denoiser worker. Options (all optional):
 *   variant      'qint8' (3.1 MB, the default) or 'fp32' (8.7 MB)
 *   infoUrl      dpdfnet.json; default: this package's models/dpdfnet.json
 *   modelUrl     the .onnx file; default: the variant's file next to infoUrl (the package ships
 *                the qint8 one)
 *   wasmPaths    onnxruntime-web's env.wasm.wasmPaths (a prefix, or { wasm, mjs });
 *                default: the runtime finds its .wasm next to itself
 *   ortUrl       URL of onnxruntime-web's ort.wasm.bundle.min.mjs, for a page with neither
 *                a bundler nor an import map entry for 'onnxruntime-web/wasm'
 *   numThreads   WebAssembly threads; default 1. More than 1 needs a cross-origin isolated page
 *                (otherwise 1 is used); for one stream it measured within noise (2) or slower (4)
 *   worker       a Worker you built from 'dpdfnet-web/worker' yourself, used instead of starting one
 *   onAudio(pcm) cleaned 16 kHz Float32Array pieces, in order, 50 ms behind the input
 *   onError(err) loading or processing failed
 */
export function createDenoiser({ variant = 'qint8', infoUrl, modelUrl, wasmPaths, ortUrl, numThreads = 1, worker, onAudio, onError } = {}) {
    const w = worker ?? new Worker(new URL('./denoiseWorker.js', import.meta.url), { type: 'module' });
    const timing = { chunks: 0, totalMs: 0, maxMs: 0 };
    let generation = 0;
    let settle;
    const ready = new Promise((resolve, reject) => {
        settle = { resolve, reject };
    });
    ready.catch(() => {}); // a caller that never awaits it must not see an unhandled rejection
    let closed = false;

    const fail = (err) => {
        settle.reject(err); // no-op once ready has settled
        onError?.(err);
    };
    w.onmessage = ({ data }) => {
        if (data.type === 'ready') settle.resolve({ chunk: data.chunk, loadMs: data.loadMs, threads: data.threads });
        else if (data.type === 'audio') {
            if (data.generation !== generation) return; // cleaned before the last reset()
            timing.chunks += 1;
            timing.totalMs += data.ms;
            timing.maxMs = Math.max(timing.maxMs, data.ms);
            onAudio?.(data.pcm);
        } else if (data.type === 'error') fail(new Error(data.message));
    };
    w.onerror = (e) => {
        e.preventDefault?.();
        fail(new Error(e.message || 'denoiser worker failed to start'));
    };
    w.postMessage({
        type: 'init',
        variant,
        infoUrl: absolute(infoUrl ?? PACKAGE_INFO),
        // A bundler renames the copied files, so the packaged model cannot be found next to the json.
        modelUrl: absolute(modelUrl ?? (infoUrl == null && variant === 'qint8' ? PACKAGE_QINT8 : undefined)),
        wasmPaths: absolutePaths(wasmPaths),
        ortUrl: absolute(ortUrl) ?? runtimeFromImportMap(),
        numThreads,
    });

    return {
        ready,
        timing,
        /** Queue 16 kHz mono audio, any length. Copies `pcm`; it is yours to reuse. */
        push(pcm) {
            if (!closed) w.postMessage({ type: 'audio', pcm });
        },
        /** Start a new stream: fresh state, queued audio dropped, no older output arrives after this. */
        reset() {
            if (closed) return;
            generation += 1;
            w.postMessage({ type: 'reset', generation });
        },
        close() {
            closed = true;
            w.terminate();
            settle.reject(new Error('closed'));
        },
    };
}
