// The core on its own, and its parity with the Python reference (fast-dpdfnet) through
// onnxruntime-web's WebAssembly build. The parity tests need the git-ignored model and fixture
// from scripts/export_model.py and are skipped without them.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { HOP, createDenoiseState, denoiseChunk, prepareStep } from '../src/dpdfnetCore.js';
import { FIXTURES, MODELS, SKIP, compare, f32, fakeInfo, fakeModel, noise, readInfo } from './helpers.mjs';

test('a chunk must be whole 10 ms frames', () => {
    const state = createDenoiseState(fakeInfo);
    assert.throws(() => prepareStep(state, new Float32Array(HOP + 1)), /whole 10 ms frames/);
    assert.throws(() => prepareStep(state, new Float32Array(0)), /whole 10 ms frames/);
    assert.equal(prepareStep(state, new Float32Array(HOP * 3)).T, 3);
});

// Analysis and synthesis use the same window, whose squares overlap-add to 1 at a 160-sample hop
// (w[n]^2 + w[n + 160]^2 = 1). So a model that returns the spectrum unchanged makes the whole
// chain a pure one-hop delay: this pins the DFT, its inverse, the window and the overlap-add.
test('with a pass-through model the output is the input one hop (10 ms) later', async () => {
    const input = noise(HOP * 50, 3);
    const state = createDenoiseState(fakeInfo);
    const run = fakeModel();
    const out = new Float32Array(input.length);
    for (let i = 0; i < input.length; i += HOP * 10) out.set(await denoiseChunk(state, input.subarray(i, i + HOP * 10), run), i);
    assert.ok(out.subarray(0, HOP).every((v) => Math.abs(v) < 1e-6), 'the first hop is silence');
    const { maxDiff } = compare(out.subarray(HOP), input.subarray(0, input.length - HOP));
    assert.ok(maxDiff < 1e-5, `max |diff| ${maxDiff}`);
});

async function runner(file) {
    const ort = await import('onnxruntime-web');
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(readFileSync(`${MODELS}/${file}`));
    return async (feeds) => {
        const tensors = Object.fromEntries(Object.entries(feeds).map(([k, v]) => [k, new ort.Tensor('float32', v.data, v.dims)]));
        const out = await session.run(tensors);
        return Object.fromEntries(Object.entries(out).map(([k, v]) => [k, v.data]));
    };
}

async function denoiseAll(file, input, chunk) {
    const state = createDenoiseState(readInfo());
    const run = await runner(file);
    const out = new Float32Array(input.length);
    for (let i = 0; i < input.length; i += chunk) out.set(await denoiseChunk(state, input.subarray(i, i + chunk), run), i);
    return out;
}

// fp32 pins the port (expect ~1e-6). qint8 also carries the runtimes' different 8-bit kernels
// (WebAssembly vs native x86): ~60 dB apart, closer than the 8-bit model is to fp32 itself
// (54 dB on the reference fixture), so only a loose bound applies.
const LIMITS = { fp32: { maxDiff: 1e-4, snrDb: 100 }, qint8: { maxDiff: 2e-2, snrDb: 50 } };

for (const [name, file] of [['fp32', 'dpdfnet_bt_fp32.onnx'], ['qint8', 'dpdfnet_bt_t10_qint8.onnx']]) {
    test(`matches the Python reference (${name}, 100 ms chunks)`, { skip: SKIP }, async () => {
        const input = f32(`${FIXTURES}/in.f32`);
        const want = f32(`${FIXTURES}/out_${name}.f32`);
        const { maxDiff, snrDb } = compare(await denoiseAll(file, input, 1600), want);
        console.log(`  ${name}: max |diff| ${maxDiff.toExponential(2)}, port-vs-reference SNR ${snrDb.toFixed(1)} dB`);
        assert.ok(maxDiff < LIMITS[name].maxDiff, `max |diff| ${maxDiff}`);
        assert.ok(snrDb > LIMITS[name].snrDb, `SNR ${snrDb} dB`);
    });
}

test('chunk size does not change the result (fp32, 40 ms vs 100 ms)', { skip: SKIP }, async () => {
    const input = f32(`${FIXTURES}/in.f32`).subarray(0, 16000 * 2);
    const a = await denoiseAll('dpdfnet_bt_fp32.onnx', input, 640);
    const b = await denoiseAll('dpdfnet_bt_fp32.onnx', input, 1600);
    assert.ok(compare(a, b).maxDiff < 1e-4);
});
