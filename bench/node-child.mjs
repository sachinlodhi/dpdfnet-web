// One measurement in a fresh Node process (so "cold" really is cold). Prints one JSON line.
// usage: node node-child.mjs '{"mode":"speed|load|delay","variant":"fp32","T":10,...}'
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { trackWasm, benchChunks, timeCreate, CHUNKS_FOR_T, WARMUP, streamLag, makeRun } from './harness.js';
import { createDenoiseState, denoiseChunk } from '../src/dpdfnetCore.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const cfg = JSON.parse(process.argv[2]);
const track = trackWasm();
const ort = await import('onnxruntime-web');
ort.env.wasm.numThreads = cfg.threads ?? 1;
ort.env.wasm.proxy = false;

const info = JSON.parse(fs.readFileSync(path.join(root, 'models/dpdfnet.json'), 'utf8'));
const meta = info.models[cfg.variant];
const bytes = new Uint8Array(fs.readFileSync(path.join(root, 'models', meta.file)));
const f32 = (f) => { const b = fs.readFileSync(path.join(root, 'fixtures', f)); return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4); };
const mem = () => { const m = process.memoryUsage(); return { rss: m.rss, heapUsed: m.heapUsed, external: m.external, arrayBuffers: m.arrayBuffers, wasmHeap: track.wasmHeapBytes() }; };
const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };

const before = mem();
const first = await timeCreate(ort, bytes, opts);
const after = mem();
const out = { cfg, ortVersion: ort.env.versions?.web, memBeforeCreate: before, memAfterCreate: after, firstCreateMs: first.ms, wasmInstantiated: track.loaded };

if (cfg.mode === 'load') {
    const warm = [];
    for (let i = 0; i < 6; i++) {
        const r = await timeCreate(ort, bytes, opts);
        warm.push(r.ms);
        await r.session.release();
    }
    out.warmCreateMs = warm;
    out.memAfterWarm = mem();
} else if (cfg.mode === 'speed') {
    const input = f32('in.f32');
    out.result = await benchChunks({ ort, session: first.session, info, input, T: cfg.T, chunks: cfg.chunks ?? CHUNKS_FOR_T[cfg.T], warmup: WARMUP });
    out.memAfterRun = mem();
} else if (cfg.mode === 'delay') {
    const input = f32('in.f32');
    const { run } = makeRun(ort, first.session);
    const state = createDenoiseState(info);
    const T = meta.fixedT ?? cfg.T;
    const n = T * 160;
    const outp = new Float32Array(Math.floor(input.length / n) * n);
    for (let i = 0; i < outp.length; i += n) outp.set(await denoiseChunk(state, input.slice(i, i + n), run), i);
    out.lagSamples = streamLag(input, outp);
    out.lagPerSecond = [];
    for (let a = 0; a + 16000 <= outp.length - 1600; a += 16000) out.lagPerSecond.push(streamLag(input, outp, a, a + 16000));
    out.lagMs = out.lagSamples / 16;
    // parity vs the Python reference output, as a sanity check that this run is the real model
    const ref = f32(cfg.variant === 'fp32' ? 'out_fp32.f32' : 'out_qint8.f32');
    let e = 0, s = 0;
    for (let i = 0; i < outp.length; i++) { e += (outp[i] - ref[i]) ** 2; s += ref[i] ** 2; }
    out.snrVsPythonDb = 10 * Math.log10(s / e);
}
out.machine = { loadavg: os.loadavg() };
console.log('@@' + JSON.stringify(out));
process.exit(0);
