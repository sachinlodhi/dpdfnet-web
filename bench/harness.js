// Shared benchmark core. Runs unchanged in Node and in a browser worker: the caller passes
// in the onnxruntime-web namespace, so this file imports nothing but dpdfnetCore.
import { HOP, createDenoiseState, prepareStep, finishStep } from '../src/dpdfnetCore.js';

const now = () => performance.now();

/** Record every WebAssembly.Memory and instance memory so the heap can be sized later. */
export function trackWasm() {
    const mems = [];
    const loaded = [];
    const seen = new Set();
    const note = (m) => { if (m && !seen.has(m)) { seen.add(m); mems.push(m); } };
    const OrigMemory = WebAssembly.Memory;
    WebAssembly.Memory = new Proxy(OrigMemory, { construct(t, a) { const m = new t(...a); note(m); return m; } });
    const origInst = WebAssembly.instantiate;
    WebAssembly.instantiate = function (src, imports) {
        const size = src && (src.byteLength ?? null);
        if (size) loaded.push({ wasmBytes: size });
        return origInst.call(this, src, imports).then((r) => {
            note((r.instance ?? r).exports?.memory);
            return r;
        });
    };
    return {
        loaded,
        wasmHeapBytes: () => mems.reduce((a, m) => a + m.buffer.byteLength, 0),
    };
}

export function stats(values) {
    const a = Float64Array.from(values).sort();
    const n = a.length;
    const q = (p) => a[Math.min(n - 1, Math.floor(p * n))];
    let sum = 0;
    for (const v of a) sum += v;
    return { n, median: q(0.5), p95: q(0.95), p99: q(0.99), mean: sum / n, min: a[0], max: a[n - 1] };
}

export function makeRun(ort, session) {
    const split = { tensor: 0, session: 0, read: 0 };
    const run = async (feeds) => {
        const t0 = now();
        const tensors = {};
        for (const [name, { data, dims }] of Object.entries(feeds)) tensors[name] = new ort.Tensor('float32', data, dims);
        const t1 = now();
        const out = await session.run(tensors);
        const t2 = now();
        const plain = {};
        for (const [name, t] of Object.entries(out)) plain[name] = t.data;
        const t3 = now();
        split.tensor += t1 - t0; split.session += t2 - t1; split.read += t3 - t2;
        return plain;
    };
    return { run, split };
}

/** Stream `input` through the model in chunks of T frames; time every stage per chunk. */
export async function benchChunks({ ort, session, info, input, T, chunks, warmup }) {
    const { run, split } = makeRun(ort, session);
    const state = createDenoiseState(info);
    const n = T * HOP;
    const total = [], prep = [], model = [], fin = [], sess = [];
    let pos = 0;
    for (let i = 0; i < warmup + chunks; i++) {
        const pcm = new Float32Array(n);
        for (let j = 0; j < n; j++) pcm[j] = input[(pos + j) % input.length];
        pos += n;
        for (const k in split) split[k] = 0;
        const t0 = now();
        const { feeds } = prepareStep(state, pcm);
        const t1 = now();
        const outputs = await run(feeds);
        const t2 = now();
        finishStep(state, outputs, T);
        const t3 = now();
        if (i >= warmup) {
            total.push(t3 - t0); prep.push(t1 - t0); model.push(t2 - t1); fin.push(t3 - t2); sess.push(split.session);
        }
    }
    const chunkMs = T * 10;
    const S = { total: stats(total), prepare: stats(prep), model: stats(model), sessionRun: stats(sess), finish: stats(fin) };
    const dsp = prep.map((v, i) => v + fin[i]);
    S.dsp = stats(dsp);
    S.chunkMs = chunkMs;
    S.rtfMedian = S.total.median / chunkMs;
    S.rtfMean = S.total.mean / chunkMs;
    S.dspShareOfMeanTotal = S.dsp.mean / S.total.mean;
    S.chunks = chunks;
    S.warmup = warmup;
    return S;
}

export async function timeCreate(ort, bytes, options) {
    const t0 = now();
    const s = await ort.InferenceSession.create(bytes, options);
    return { session: s, ms: now() - t0 };
}

export const CHUNKS_FOR_T = { 1: 1500, 2: 1000, 4: 600, 10: 400 };
export const WARMUP = 60;

/** Whitened cross-correlation of output against input over [from, to): the peak lag is the delay in samples. */
export function streamLag(input, output, from = 0, to = input.length, maxLag = 1600) {
    const w = (x) => { const y = new Float32Array(x.length); for (let k = 2; k < x.length; k++) y[k] = x[k] - 1.8 * x[k - 1] + 0.81 * x[k - 2]; return y; };
    const a = w(input), b = w(output);
    const end = Math.min(to, input.length, output.length - maxLag);
    let best = -1, bestV = -Infinity;
    for (let lag = 0; lag <= maxLag; lag++) {
        let s = 0;
        for (let i = from; i < end; i++) s += b[i + lag] * a[i];
        if (s > bestV) { bestV = s; best = lag; }
    }
    return best;
}
