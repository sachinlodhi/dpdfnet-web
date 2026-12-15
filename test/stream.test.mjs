// The worker's stream (queueing, chunking, reset) with a stand-in model: no model files needed.
import test from 'node:test';
import assert from 'node:assert/strict';
import { HOP } from '../src/dpdfnetCore.js';
import { createStream } from '../src/stream.js';
import { fakeInfo, fakeModel, noise } from './helpers.mjs';

const CHUNK = 10 * HOP;

/** A stream on a fake model with memory, and everything it has output so far. */
function open(options = {}) {
    const pieces = [];
    const stream = createStream(fakeInfo, fakeModel({ memory: true, ...options }), { chunk: CHUNK, onAudio: (pcm) => pieces.push(pcm) });
    const output = () => Float32Array.from(pieces.flatMap((p) => Array.from(p)));
    return { stream, output };
}

async function alone(input) {
    const { stream, output } = open();
    await stream.push(input);
    return output();
}

test('the stand-in model has memory, so the tests below can see mixed-up state', async () => {
    const x = noise(CHUNK * 4, 5);
    const quiet = Float32Array.from(x, (v) => v * 0.01);
    const { stream, output } = open();
    await stream.push(quiet);
    await stream.push(x);
    assert.notDeepEqual(output().subarray(CHUNK * 4), await alone(x));
});

test('a chunk must be whole 10 ms frames', () => {
    assert.throws(() => createStream(fakeInfo, fakeModel(), { chunk: CHUNK + 1, onAudio() {} }), /whole 10 ms frames/);
});

test('how the audio is split into pushes does not change the output', async () => {
    const x = noise(CHUNK * 6 + 700, 7);
    const { stream, output } = open();
    for (let i = 0, size = 37; i < x.length; i += size, size = (size * 7) % 2501 + 1) stream.push(x.subarray(i, i + size));
    await stream.push(new Float32Array(0));
    const whole = await alone(x);
    assert.equal(output().length, CHUNK * 6);
    assert.deepEqual(output(), whole);
});

test('two streams do not share state', async () => {
    const a = noise(CHUNK * 5, 11);
    const b = noise(CHUNK * 5, 12, 0.05);
    const A = open();
    const B = open();
    for (let i = 0; i < a.length; i += CHUNK / 2) {
        A.stream.push(a.subarray(i, i + CHUNK / 2));
        B.stream.push(b.subarray(i, i + CHUNK / 2));
    }
    await Promise.all([A.stream.push(new Float32Array(0)), B.stream.push(new Float32Array(0))]);
    assert.deepEqual(A.output(), await alone(a));
    assert.deepEqual(B.output(), await alone(b));
});

test('reset() starts over: same output as a fresh stream, queued input dropped', async () => {
    const before = noise(CHUNK * 3 + 900, 21); // 900 samples stay queued
    const after = noise(CHUNK * 4, 22);
    const { stream, output } = open();
    await stream.push(before);
    const n = output().length;
    stream.reset();
    await stream.push(after);
    assert.deepEqual(output().subarray(n), await alone(after));
});

test('a chunk being cleaned when reset() is called is not delivered', async () => {
    const after = noise(CHUNK * 2, 31);
    const { stream, output } = open({ delayMs: 5 });
    const inFlight = stream.push(noise(CHUNK, 30));
    stream.reset();
    await Promise.all([inFlight, stream.push(after)]);
    assert.deepEqual(output(), await alone(after));
});

test('a failed model call is reported and the stream keeps going', async () => {
    let calls = 0;
    const model = fakeModel();
    const run = async (feeds) => {
        calls += 1;
        if (calls === 1) throw new Error('boom');
        return model(feeds);
    };
    const pieces = [];
    const stream = createStream(fakeInfo, run, { chunk: CHUNK, onAudio: (pcm) => pieces.push(pcm) });
    await assert.rejects(stream.push(noise(CHUNK, 40)), /boom/);
    await stream.push(noise(CHUNK, 41));
    assert.equal(pieces.length, 1);
});
