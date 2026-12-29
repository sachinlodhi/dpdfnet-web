// Makes the listening samples in samples/: 10-second excerpts of four noisy recordings from Ceva's
// DPDFNet evaluation set (Apache-2.0), before and after denoising with this package's default 8-bit
// model. Downloads about 32 MB.
//
//   node scripts/make_samples.mjs [--cache DIR]      (default cache: .cache/samples)
import { mkdir, readFile, writeFile, stat } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { denoiseArray } from '../src/node.js';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const OUT = join(ROOT, 'samples');
const REPO = 'Ceva-IP/DPDFNet_EvalSet';
const REV = '24866d8ae065f0518aef0f5f0c6200f31166af98'; // the same pin as eval/fetch_data.py
const RATE = 16000;
const SECONDS = 10;
const MIN_START = 20; // seconds: the excerpt never starts in the model's first 20 s
const FRAME = 320; // 20 ms, for finding speech in the clean reference
const FADE = 320; // 20 ms fade in and out, the same on both files, so the cuts do not click

// Four everyday scenes at 5 dB SNR. In each scene, the clip whose PESQ-WB gain (js_qint8 over noisy, in
// eval/results/quality_ceva.json) is closest to the median gain over all 81 evaluated clips (1.83).
const CLIPS = [
    { name: 'street', id: 'french_street_snr5_rt60none_0_mixture' },
    { name: 'restaurant', id: 'spanish_restaurant_snr5_rt60none_0_mixture' },
    { name: 'car', id: 'spanish_car_snr5_rt60none_0_mixture' },
    { name: 'train', id: 'french_train_snr5_rt60none_0_mixture' },
];

const args = process.argv.slice(2);
const cache = resolve(args.includes('--cache') ? args[args.indexOf('--cache') + 1] : join(ROOT, '.cache', 'samples'));

async function fetchOnce(rel) {
    const dest = join(cache, rel.replace('/', '_'));
    try {
        await stat(dest);
        return dest;
    } catch {}
    const url = `https://huggingface.co/datasets/${REPO}/resolve/${REV}/${rel}`;
    for (let attempt = 1; ; attempt++) {
        try {
            const res = await fetch(url);
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            await writeFile(dest, Buffer.from(await res.arrayBuffer()));
            return dest;
        } catch (e) {
            if (attempt === 4) throw new Error(`download failed: ${url}: ${e.message}`);
        }
    }
}

// The evaluation set is 16 kHz mono 16-bit PCM; anything else is an error.
function readWav16(buf) {
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const tag = (at) => buf.toString('latin1', at, at + 4);
    if (tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('not a WAV file');
    let fmt = null;
    for (let at = 12; at + 8 <= buf.length; ) {
        const id = tag(at);
        const size = view.getUint32(at + 4, true);
        if (id === 'fmt ') {
            fmt = { format: view.getUint16(at + 8, true), channels: view.getUint16(at + 10, true), rate: view.getUint32(at + 12, true), bits: view.getUint16(at + 22, true) };
            if (fmt.format !== 1 || fmt.channels !== 1 || fmt.rate !== RATE || fmt.bits !== 16) throw new Error(`expected 16 kHz mono 16-bit PCM, got ${JSON.stringify(fmt)}`);
        } else if (id === 'data' && fmt) {
            const n = Math.floor(Math.min(size, buf.length - at - 8) / 2);
            const pcm = new Float32Array(n);
            for (let i = 0; i < n; i++) pcm[i] = view.getInt16(at + 8 + 2 * i, true) / 0x8000;
            return pcm;
        }
        at += 8 + size + (size & 1);
    }
    throw new Error('WAV file has no audio data');
}

// A plain 44-byte header and the samples: no metadata chunks.
function writeWav16(pcm) {
    const buf = Buffer.alloc(44 + pcm.length * 2);
    buf.write('RIFF', 0);
    buf.writeUInt32LE(36 + pcm.length * 2, 4);
    buf.write('WAVEfmt ', 8);
    buf.writeUInt32LE(16, 16);
    buf.writeUInt16LE(1, 20);
    buf.writeUInt16LE(1, 22);
    buf.writeUInt32LE(RATE, 24);
    buf.writeUInt32LE(RATE * 2, 28);
    buf.writeUInt16LE(2, 32);
    buf.writeUInt16LE(16, 34);
    buf.write('data', 36);
    buf.writeUInt32LE(pcm.length * 2, 40);
    for (let i = 0; i < pcm.length; i++) buf.writeInt16LE(Math.round(Math.max(-1, Math.min(1, pcm[i])) * 0x7fff), 44 + 2 * i);
    return buf;
}

// The 10 s window, starting at least MIN_START s in, with the most 20 ms frames of speech in the clean
// reference (a frame counts as speech within 30 dB of the clip's 95th-percentile frame level).
function pickWindow(clean) {
    const levels = [];
    for (let i = 0; i + FRAME <= clean.length; i += FRAME) {
        let sum = 0;
        for (let j = i; j < i + FRAME; j++) sum += clean[j] * clean[j];
        levels.push(10 * Math.log10(sum / FRAME + 1e-12));
    }
    const threshold = [...levels].sort((a, b) => a - b)[Math.floor(levels.length * 0.95)] - 30;
    const active = levels.map((db) => (db > threshold ? 1 : 0));
    const span = (SECONDS * RATE) / FRAME;
    const step = RATE / 2 / FRAME; // try a start every 0.5 s
    let best = null;
    for (let f = (MIN_START * RATE) / FRAME; f + span <= active.length; f += step) {
        let count = 0;
        for (let k = f; k < f + span; k++) count += active[k];
        if (!best || count > best.count) best = { start: f * FRAME, count };
    }
    return { start: best.start, speech: best.count / span };
}

function fade(x) {
    for (let i = 0; i < FADE; i++) {
        const g = 0.5 - 0.5 * Math.cos((Math.PI * i) / FADE);
        x[i] *= g;
        x[x.length - 1 - i] *= g;
    }
    return x;
}

function siSnr(est, ref) {
    const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
    const me = mean(est), mr = mean(ref);
    let dot = 0, rr = 0;
    for (let i = 0; i < ref.length; i++) {
        dot += (est[i] - me) * (ref[i] - mr);
        rr += (ref[i] - mr) ** 2;
    }
    const a = dot / rr;
    let t = 0, n = 0;
    for (let i = 0; i < ref.length; i++) {
        const target = a * (ref[i] - mr);
        t += target ** 2;
        n += (est[i] - me - target) ** 2;
    }
    return 10 * Math.log10(t / n);
}

const peakDb = (x) => 20 * Math.log10(x.reduce((m, v) => Math.max(m, Math.abs(v)), 0));

await mkdir(cache, { recursive: true });
await mkdir(OUT, { recursive: true });
for (const clip of CLIPS) {
    const noisy = readWav16(await readFile(await fetchOnce(`Noisy/${clip.id}_noisy.wav`)));
    const clean = readWav16(await readFile(await fetchOnce(`Clean/${clip.id}_clean.wav`)));
    if (noisy.length !== clean.length) throw new Error(`${clip.id}: noisy and clean differ in length`);
    const denoised = await denoiseArray(noisy); // the whole recording, as a stream would see it
    const { start, speech } = pickWindow(clean);
    const end = start + SECONDS * RATE;
    const cut = (x) => fade(x.slice(start, end));
    const [n, d, c] = [cut(noisy), cut(denoised), cut(clean)];
    await writeFile(join(OUT, `${clip.name}-noisy.wav`), writeWav16(n));
    await writeFile(join(OUT, `${clip.name}-denoised.wav`), writeWav16(d));
    console.log(JSON.stringify({
        sample: clip.name,
        source: clip.id,
        start_s: start / RATE,
        end_s: end / RATE,
        speech_share: +speech.toFixed(2),
        si_snr_db: { noisy: +siSnr(n, c).toFixed(1), denoised: +siSnr(d, c).toFixed(1) },
        peak_dbfs: { noisy: +peakDb(n).toFixed(1), denoised: +peakDb(d).toFixed(1) },
    }));
}
