// Node convenience: denoise a whole recording at once with onnxruntime-web's WebAssembly
// build (no native addon). 16 kHz mono in, 16 kHz mono out, same length, the 50 ms delay removed.
import { readFile, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';
import { DELAY_SAMPLES, RATE, createDenoiseState, denoiseChunk } from './dpdfnetCore.js';
import { modelEntry, openModel } from './model.js';

const MODELS = fileURLToPath(new URL('../models/', import.meta.url));

/**
 * Denoise `pcm` (16 kHz mono Float32Array). Options:
 *   variant     'qint8' (default) or 'fp32'
 *   infoPath    dpdfnet.json; default: this package's models/dpdfnet.json
 *   modelPath   the .onnx file; default: the variant's file next to infoPath
 * Resolves to the cleaned audio, the same length as `pcm` and aligned with it.
 */
export async function denoiseArray(pcm, { variant = 'qint8', infoPath = join(MODELS, 'dpdfnet.json'), modelPath } = {}) {
    const info = JSON.parse(await readFile(infoPath, 'utf8'));
    const entry = modelEntry(info, variant);
    ort.env.wasm.numThreads = 1; // more threads measured slower for one stream in Node
    const model = await openModel(ort, entry, await readFile(modelPath ?? join(dirname(infoPath), entry.file)));
    try {
        // Pad with silence so the last real sample makes it through the delay.
        const padded = new Float32Array(Math.ceil((pcm.length + DELAY_SAMPLES) / model.chunk) * model.chunk);
        padded.set(pcm);
        const out = new Float32Array(padded.length);
        const state = createDenoiseState(info);
        for (let i = 0; i < padded.length; i += model.chunk) {
            out.set(await denoiseChunk(state, padded.subarray(i, i + model.chunk), model.run), i);
        }
        return out.slice(DELAY_SAMPLES, DELAY_SAMPLES + pcm.length);
    } finally {
        await model.close();
    }
}

/**
 * Denoise a 16 kHz WAV file (16, 24 or 32-bit integer, or 32-bit float; channels are mixed to
 * mono). Options are denoiseArray's, plus `out`: a path to write the result to as a 16-bit WAV.
 * Resolves to the cleaned audio.
 */
export async function denoiseFile(path, { out, ...options } = {}) {
    const { rate, pcm } = readWav(await readFile(path));
    if (rate !== RATE) throw new Error(`${path} is ${rate} Hz; the model takes 16 kHz (e.g. ffmpeg -i in.wav -ar 16000 -ac 1 out.wav)`);
    const clean = await denoiseArray(pcm, options);
    if (out) await writeFile(out, writeWav(clean));
    return clean;
}

function readWav(buf) {
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const tag = (at) => String.fromCharCode(buf[at], buf[at + 1], buf[at + 2], buf[at + 3]);
    if (buf.length < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('not a WAV file');
    let fmt = null;
    for (let at = 12; at + 8 <= buf.length; ) {
        const id = tag(at);
        const size = view.getUint32(at + 4, true);
        const body = at + 8;
        if (id === 'fmt ') {
            const format = view.getUint16(body, true);
            fmt = {
                float: (format === 0xfffe ? view.getUint16(body + 24, true) : format) === 3,
                channels: view.getUint16(body + 2, true),
                rate: view.getUint32(body + 4, true),
                bytes: view.getUint16(body + 14, true) / 8,
            };
        } else if (id === 'data' && fmt) {
            return { rate: fmt.rate, pcm: decode(view, body, Math.min(size, buf.length - body), fmt) };
        }
        at = body + size + (size & 1);
    }
    throw new Error('WAV file has no audio data');
}

function decode(view, start, size, { float, channels, bytes }) {
    const read = float && bytes === 4 ? (at) => view.getFloat32(at, true)
        : bytes === 2 ? (at) => view.getInt16(at, true) / 0x8000
        : bytes === 3 ? (at) => ((view.getUint8(at + 2) << 24) | (view.getUint16(at, true) << 8)) / 0x80000000
        : bytes === 4 && !float ? (at) => view.getInt32(at, true) / 0x80000000
        : null;
    if (!read) throw new Error(`unsupported WAV sample format (${bytes * 8}-bit${float ? ' float' : ''})`);
    const frame = bytes * channels;
    const pcm = new Float32Array(Math.floor(size / frame));
    for (let i = 0; i < pcm.length; i++) {
        let sum = 0;
        for (let c = 0; c < channels; c++) sum += read(start + i * frame + c * bytes);
        pcm[i] = sum / channels;
    }
    return pcm;
}

function writeWav(pcm) {
    const buf = Buffer.alloc(44 + pcm.length * 2);
    buf.write('RIFF', 0);
    buf.writeUInt32LE(36 + pcm.length * 2, 4);
    buf.write('WAVEfmt ', 8);
    buf.writeUInt32LE(16, 16); // fmt chunk size
    buf.writeUInt16LE(1, 20); // integer PCM
    buf.writeUInt16LE(1, 22); // mono
    buf.writeUInt32LE(RATE, 24);
    buf.writeUInt32LE(RATE * 2, 28); // bytes per second
    buf.writeUInt16LE(2, 32); // bytes per frame
    buf.writeUInt16LE(16, 34); // bits per sample
    buf.write('data', 36);
    buf.writeUInt32LE(pcm.length * 2, 40);
    for (let i = 0; i < pcm.length; i++) buf.writeInt16LE(Math.round(Math.max(-1, Math.min(1, pcm[i])) * 0x7fff), 44 + i * 2);
    return buf;
}
