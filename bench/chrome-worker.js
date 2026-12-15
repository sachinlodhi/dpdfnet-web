// Inference in a dedicated module worker, as an app would run it.
import { trackWasm, benchChunks, timeCreate, CHUNKS_FOR_T, WARMUP } from './harness.js';

onmessage = async ({ data: cfg }) => {
    try { postMessage(await go(cfg)); } catch (e) { postMessage({ error: String(e?.stack ?? e), cfg }); }
};

const jsHeap = () => (performance.memory ? { used: performance.memory.usedJSHeapSize, total: performance.memory.totalJSHeapSize } : null);

async function go(cfg) {
    const track = trackWasm();
    const tImport = performance.now();
    const ort = await import('/ort/ort.wasm.min.mjs');
    const importMs = performance.now() - tImport;
    ort.env.wasm.numThreads = cfg.threads ?? 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = '/ort/';

    const tFetch = performance.now();
    const info = await (await fetch('/models/dpdfnet.json')).json();
    const meta = info.models[cfg.variant];
    const bytes = new Uint8Array(await (await fetch('/models/' + meta.file)).arrayBuffer());
    const fetchMs = performance.now() - tFetch;
    const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };

    const heapBefore = jsHeap();
    const first = await timeCreate(ort, bytes, opts);
    const out = {
        cfg, crossOriginIsolated, hasSAB: typeof SharedArrayBuffer !== 'undefined', hardwareConcurrency: navigator.hardwareConcurrency,
        importMs, fetchModelAndInfoMs: fetchMs, firstCreateMs: first.ms, wasmInstantiated: track.loaded,
        heapBefore, heapAfterCreate: jsHeap(), wasmHeapAfterCreate: track.wasmHeapBytes(),
        timerNote: 'performance.now resolution is 100 us (5 us when cross-origin isolated)',
    };
    if (cfg.mode === 'load') {
        const warm = [];
        for (let i = 0; i < 6; i++) { const r = await timeCreate(ort, bytes, opts); warm.push(r.ms); await r.session.release(); }
        out.hotCreateMs = warm;
    } else {
        const input = new Float32Array(await (await fetch('/fixtures/in.f32')).arrayBuffer());
        out.result = await benchChunks({ ort, session: first.session, info, input, T: cfg.T, chunks: cfg.chunks ?? CHUNKS_FOR_T[cfg.T], warmup: WARMUP });
        out.heapAfterRun = jsHeap();
        out.wasmHeapAfterRun = track.wasmHeapBytes();
    }
    return out;
}
