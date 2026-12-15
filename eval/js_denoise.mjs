// Denoise every file in eval/data/manifest.json with the JavaScript port, the way a
// streaming app does: onnxruntime-web (WebAssembly, 1 thread) in Node, a fresh stream per
// file, 100 ms chunks, the end padded with silence, and the first 20 ms (320 samples)
// dropped, as fast-dpdfnet's enhance() does. Measured here, the output still lags the
// input by another 480 samples (30 ms, the model's look-ahead), so each file is written
// 480 samples longer than its input: samples [0, N) are the enhance()-style alignment,
// samples [480, N + 480) line up with the input (metrics.py uses the latter).
//
// Writes eval/work/out/js_<variant>/<set>/<id>.f32 (float32 LE, N + 480 samples).
// Usage: node eval/js_denoise.mjs [--sets ceva,vbd,vbd_remix] [--variants fp32,qint8] [--shard i/n] [--models dir]
//        [--warmup S]   warm start: feed S seconds of the file's own noise (noisy - clean) first and
//                       drop that part of the output; writes js_<variant>_warm/ instead
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';
import { createDenoiseState, denoiseChunk } from '../src/dpdfnetCore.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(
    process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith('--') ? [...acc, [a.slice(2), all[i + 1]]] : acc), []),
);
const MODELS = args.models ?? join(HERE, '..', 'models');
const VARIANTS = (args.variants ?? 'fp32,qint8').split(',');
const SETS = (args.sets ?? 'ceva,vbd,vbd_remix').split(',');
const [shard, shards] = (args.shard ?? '0/1').split('/').map(Number);
const WARMUP = Math.round(Number(args.warmup ?? 0) * 16000);
const SUFFIX = WARMUP ? '_warm' : '';
const CHUNK = 1600; // 100 ms
const DELAY = 320; // 20 ms, the delay fast-dpdfnet's enhance() trims
const LOOKAHEAD = 480; // 30 ms more, measured by cross-correlation (see RESULTS.md)

ort.env.wasm.numThreads = 1;

/** Minimal WAV reader: PCM 16/24/32-bit or float32, any channel count (mixed to mono). */
export function readWav(path) {
    const b = readFileSync(path);
    const v = new DataView(b.buffer, b.byteOffset, b.byteLength);
    if (b.toString('ascii', 0, 4) !== 'RIFF' || b.toString('ascii', 8, 12) !== 'WAVE') throw new Error(`${path}: not a WAV`);
    let fmt = null;
    for (let p = 12; p + 8 <= b.length; ) {
        const id = b.toString('ascii', p, p + 4);
        const len = v.getUint32(p + 4, true);
        if (id === 'fmt ') {
            let format = v.getUint16(p + 8, true);
            if (format === 0xfffe) format = v.getUint16(p + 32, true); // WAVE_FORMAT_EXTENSIBLE
            fmt = { format, channels: v.getUint16(p + 10, true), rate: v.getUint32(p + 12, true), bits: v.getUint16(p + 22, true) };
        } else if (id === 'data') {
            const { format, channels, rate, bits } = fmt;
            const bytes = bits / 8;
            const n = Math.floor(Math.min(len, b.length - p - 8) / (bytes * channels));
            const out = new Float32Array(n);
            for (let i = 0; i < n; i++) {
                let s = 0;
                for (let c = 0; c < channels; c++) {
                    const o = p + 8 + (i * channels + c) * bytes;
                    if (format === 3) s += v.getFloat32(o, true);
                    else if (bits === 16) s += v.getInt16(o, true) / 32768;
                    else if (bits === 24) s += ((v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getInt8(o + 2) << 16)) / 8388608);
                    else if (bits === 32) s += v.getInt32(o, true) / 2147483648;
                    else throw new Error(`${path}: ${bits}-bit PCM`);
                }
                out[i] = s / channels;
            }
            return { rate, data: out };
        }
        p += 8 + len + (len % 2);
    }
    throw new Error(`${path}: no data chunk`);
}

async function runner(file) {
    const session = await ort.InferenceSession.create(readFileSync(join(MODELS, file)), {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
    });
    return async (feeds) => {
        const tensors = {};
        for (const [name, { data, dims }] of Object.entries(feeds)) tensors[name] = new ort.Tensor('float32', data, dims);
        const out = await session.run(tensors);
        const plain = {};
        for (const [name, t] of Object.entries(out)) plain[name] = t.data;
        return plain;
    };
}

/** Stream x through a fresh denoiser in 100 ms chunks; returns N + 480 samples after the 320 trim. */
export async function denoiseStream(info, run, x) {
    const total = Math.ceil((x.length + DELAY + LOOKAHEAD) / CHUNK) * CHUNK;
    const padded = new Float32Array(total);
    padded.set(x);
    const state = createDenoiseState(info);
    const out = new Float32Array(total);
    for (let i = 0; i < total; i += CHUNK) out.set(await denoiseChunk(state, padded.subarray(i, i + CHUNK), run), i);
    return out.slice(DELAY, DELAY + x.length + LOOKAHEAD);
}

async function main() {
    const data = join(HERE, 'data');
    const manifest = JSON.parse(readFileSync(join(data, 'manifest.json'), 'utf8'));
    const info = JSON.parse(readFileSync(join(MODELS, 'dpdfnet.json'), 'utf8'));
    const runs = {};
    for (const v of VARIANTS) runs[v] = await runner(info.models[v].file);
    const mine = manifest.filter((it) => SETS.includes(it.set)).filter((_, i) => i % shards === shard);
    let audioS = 0;
    let busyMs = 0;
    for (const [k, it] of mine.entries()) {
        const targets = VARIANTS.map((v) => [v, join(HERE, 'work', 'out', `js_${v}${SUFFIX}`, it.set, `${it.id}.f32`)]).filter(([, p]) => !existsSync(p));
        if (!targets.length) continue;
        const { rate, data: x } = readWav(join(data, it.noisy));
        if (rate !== 16000) throw new Error(`${it.noisy}: ${rate} Hz`);
        let input = x;
        if (WARMUP) {
            const clean = readWav(join(data, it.clean)).data;
            const gain = it.ref_gain ?? 1;
            input = new Float32Array(WARMUP + x.length);
            for (let i = 0; i < WARMUP; i++) input[i] = x[i % x.length] - gain * clean[i % x.length];
            input.set(x, WARMUP);
        }
        for (const [v, path] of targets) {
            const t0 = performance.now();
            const y = (await denoiseStream(info, runs[v], input)).slice(WARMUP);
            busyMs += performance.now() - t0;
            audioS += x.length / 16000;
            mkdirSync(dirname(path), { recursive: true });
            writeFileSync(path, Buffer.from(y.buffer, y.byteOffset, y.byteLength));
        }
        if (k % 25 === 0) console.log(`shard ${shard}/${shards}: ${k + 1}/${mine.length}`);
    }
    console.log(`shard ${shard}/${shards} done: ${audioS.toFixed(0)} s of audio in ${(busyMs / 1000).toFixed(0)} s`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) await main();
