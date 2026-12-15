// The Node helper. Only the first test runs without the git-ignored model and fixture.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DELAY_SAMPLES } from '../src/dpdfnetCore.js';
import { denoiseArray, denoiseFile } from '../src/node.js';
import { FIXTURES, MODELS, SKIP, compare, f32 } from './helpers.mjs';

const dir = mkdtempSync(join(tmpdir(), 'dpdfnet-web-test-'));
test.after(() => rmSync(dir, { recursive: true, force: true }));
const paths = { infoPath: `${MODELS}/dpdfnet.json` };

/** A minimal WAV: integer PCM for bits 16, IEEE float for bits 32. */
function wav(pcm, { rate = 16000, bits = 16 } = {}) {
    const bytes = bits / 8;
    const buf = Buffer.alloc(44 + pcm.length * bytes);
    buf.write('RIFF', 0);
    buf.writeUInt32LE(36 + pcm.length * bytes, 4);
    buf.write('WAVEfmt ', 8);
    buf.writeUInt32LE(16, 16);
    buf.writeUInt16LE(bits === 32 ? 3 : 1, 20);
    buf.writeUInt16LE(1, 22);
    buf.writeUInt32LE(rate, 24);
    buf.writeUInt32LE(rate * bytes, 28);
    buf.writeUInt16LE(bytes, 32);
    buf.writeUInt16LE(bits, 34);
    buf.write('data', 36);
    buf.writeUInt32LE(pcm.length * bytes, 40);
    pcm.forEach((v, i) => (bits === 32 ? buf.writeFloatLE(v, 44 + i * 4) : buf.writeInt16LE(Math.round(v * 0x7fff), 44 + i * 2)));
    return buf;
}

test('denoiseFile refuses audio that is not 16 kHz', async () => {
    const path = join(dir, '44k.wav');
    writeFileSync(path, wav(new Float32Array(4410), { rate: 44100 }));
    await assert.rejects(denoiseFile(path), /44100 Hz; the model takes 16 kHz/);
});

test('denoiseArray matches the Python reference with the 50 ms delay removed (fp32)', { skip: SKIP }, async () => {
    const input = f32(`${FIXTURES}/in.f32`);
    const want = f32(`${FIXTURES}/out_fp32.f32`).subarray(DELAY_SAMPLES);
    const got = await denoiseArray(input, { ...paths, variant: 'fp32' });
    assert.equal(got.length, input.length);
    const { maxDiff } = compare(got.subarray(0, want.length), want);
    assert.ok(maxDiff < 1e-4, `max |diff| ${maxDiff}`);
});

test('denoiseFile reads a float WAV exactly as the array, and writes a 16-bit WAV', { skip: SKIP }, async () => {
    const input = f32(`${FIXTURES}/in.f32`).subarray(0, 16000 * 2);
    const path = join(dir, 'in.wav');
    const out = join(dir, 'out.wav');
    writeFileSync(path, wav(input, { bits: 32 }));
    const fromFile = await denoiseFile(path, { ...paths, out });
    assert.deepEqual(fromFile, await denoiseArray(input, paths));
    assert.equal(statSync(out).size, 44 + input.length * 2);
    assert.equal(readFileSync(out).toString('latin1', 0, 4), 'RIFF');
});

/** A 24-bit stereo WAV in the extensible format, the same audio in both channels, and what it decodes to. */
function wav24Stereo(pcm) {
    const frame = 6;
    const buf = Buffer.alloc(68 + pcm.length * frame);
    buf.write('RIFF', 0);
    buf.writeUInt32LE(buf.length - 8, 4);
    buf.write('WAVEfmt ', 8);
    buf.writeUInt32LE(40, 16);
    buf.writeUInt16LE(0xfffe, 20); // WAVE_FORMAT_EXTENSIBLE
    buf.writeUInt16LE(2, 22);
    buf.writeUInt32LE(16000, 24);
    buf.writeUInt32LE(16000 * frame, 28);
    buf.writeUInt16LE(frame, 32);
    buf.writeUInt16LE(24, 34);
    buf.writeUInt16LE(22, 36); // extension size
    buf.writeUInt16LE(24, 38); // valid bits
    buf.writeUInt32LE(3, 40); // front left and right
    buf.writeUInt16LE(1, 44); // sub-format GUID starting 0x0001: integer PCM
    buf.write('data', 60);
    buf.writeUInt32LE(pcm.length * frame, 64);
    const decoded = new Float32Array(pcm.length);
    pcm.forEach((x, i) => {
        const v = Math.max(-0x800000, Math.min(0x7fffff, Math.round(x * 0x800000)));
        buf.writeIntLE(v, 68 + i * frame, 3);
        buf.writeIntLE(v, 68 + i * frame + 3, 3);
        decoded[i] = v / 0x800000;
    });
    return { file: buf, decoded };
}

test('denoiseFile reads a 24-bit stereo WAV in the extensible format', { skip: SKIP }, async () => {
    const { file, decoded } = wav24Stereo(f32(`${FIXTURES}/in.f32`).subarray(0, 16000));
    const path = join(dir, 'in24.wav');
    writeFileSync(path, file);
    assert.deepEqual(await denoiseFile(path, paths), await denoiseArray(decoded, paths));
});
