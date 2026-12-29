// Makes the listening samples in samples/: noisy speech, before and after denoising with this package's
// default 8-bit model, plus samples/manifest.json describing each pair. samples/README.md explains the choices.
//
//   node scripts/make_samples.mjs [--cache DIR]      (default cache: .cache/samples; downloads about 40 MB)
//
// Two kinds of sample:
//   - French and Spanish: excerpts of noisy recordings from Ceva's DPDFNet evaluation set (Apache-2.0).
//   - English and Hindi, which that set does not have: a sentence from Google's FLEURS test set (CC BY 4.0),
//     mixed at 5 dB SNR with background noise taken from the same Ceva recordings.
import { mkdir, readFile, writeFile, stat } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';
import { createGunzip } from 'node:zlib';
import { denoiseArray } from '../src/node.js';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const OUT = join(ROOT, 'samples');
const RATE = 16000;
const CEVA = { repo: 'Ceva-IP/DPDFNet_EvalSet', rev: '24866d8ae065f0518aef0f5f0c6200f31166af98' }; // as eval/fetch_data.py
const FLEURS = { repo: 'google/fleurs', rev: '70bb2e84b976b7e960aa89f1c648e09c59f894dd' };
const FADE = 320; // 20 ms fade in and out, the same on both files of a pair, so the cuts do not click

// Ceva clips: four everyday scenes at 5 dB SNR; in each, the clip whose PESQ-WB gain (js_qint8 over noisy,
// eval/results/quality_ceva.json) is closest to the median gain over all 81 evaluated clips (1.83).
// The excerpt is the 10 s with the most speech in the clean reference, starting at least 20 s in.
const CEVA_CLIPS = [
    { name: 'french-street', language: 'French', scene: 'street', id: 'french_street_snr5_rt60none_0_mixture' },
    { name: 'spanish-restaurant', language: 'Spanish', scene: 'restaurant', id: 'spanish_restaurant_snr5_rt60none_0_mixture' },
    { name: 'spanish-car', language: 'Spanish', scene: 'car', id: 'spanish_car_snr5_rt60none_0_mixture' },
    { name: 'french-train', language: 'French', scene: 'train', id: 'french_train_snr5_rt60none_0_mixture' },
];
const SECONDS = 10;
const MIN_START = 20;
const FRAME = 320;

// FLEURS mixes: in each language, the first female and the first male test utterance of 9 to 12 s in the
// archive's order whose own recording is clean: its quietest 20 ms frames (10th percentile) at least 30 dB
// below its loudest (95th percentile), and that the model leaves nearly unchanged when no noise is added
// (SI-SNR of at least 15 dB against itself). Some FLEURS recordings carry their own background noise or room
// echo, which makes them a poor clean reference. Every recording skipped is listed in manifest.json. The noise is Ceva's noisy recording minus its clean reference (the set's mixtures are
// additive), from `noiseAt` seconds on. LEAD_IN seconds of noise come first, so the denoiser is already
// running when the speech starts, as in a live stream; the excerpt keeps 0.5 s on either side of the sentence.
const FLEURS_MIXES = [
    { name: 'english-street', language: 'English', scene: 'street', lang: 'en_us', gender: 'FEMALE', noise: 'french_street_snr5_rt60none_0_mixture', noiseAt: 0 },
    { name: 'english-restaurant', language: 'English', scene: 'restaurant', lang: 'en_us', gender: 'MALE', noise: 'spanish_restaurant_snr5_rt60none_0_mixture', noiseAt: 0 },
    { name: 'hindi-street', language: 'Hindi', scene: 'street', lang: 'hi_in', gender: 'MALE', noise: 'french_street_snr5_rt60none_0_mixture', noiseAt: 60 },
    { name: 'hindi-restaurant', language: 'Hindi', scene: 'restaurant', lang: 'hi_in', gender: 'FEMALE', noise: 'spanish_restaurant_snr5_rt60none_0_mixture', noiseAt: 60 },
];
const MIX_SNR = 5; // dB: speech energy over noise energy, across the sentence
const SPEECH_RMS = -26; // dBFS: the sentence's level before mixing
const LEAD_IN = 5;
const MARGIN = 0.5;
const MIN_LEN = 9;
const MAX_LEN = 12;
const MIN_SPREAD = 30; // dB
const MIN_SELF_SI_SNR = 15; // dB

function spreadDb(x) {
    const levels = [];
    for (let i = 0; i + FRAME <= x.length; i += FRAME) {
        let sum = 0;
        for (let j = i; j < i + FRAME; j++) sum += x[j] * x[j];
        levels.push(10 * Math.log10(sum / FRAME + 1e-12));
    }
    levels.sort((a, b) => a - b);
    return levels[Math.floor(levels.length * 0.95)] - levels[Math.floor(levels.length * 0.1)];
}

const args = process.argv.slice(2);
const cache = resolve(args.includes('--cache') ? args[args.indexOf('--cache') + 1] : join(ROOT, '.cache', 'samples'));

async function download(url, dest) {
    try {
        await stat(dest);
        return dest;
    } catch {}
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
const hf = ({ repo, rev }, rel) => `https://huggingface.co/datasets/${repo}/resolve/${rev}/${rel}`;
const ceva = async (rel) => readWav(await readFile(await download(hf(CEVA, rel), join(cache, rel.replace('/', '_')))));

// 16 kHz mono WAV, 16-bit integer or 32-bit float; anything else is an error.
function readWav(buf) {
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const tag = (at) => buf.toString('latin1', at, at + 4);
    if (tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('not a WAV file');
    let fmt = null;
    for (let at = 12; at + 8 <= buf.length; ) {
        const id = tag(at);
        const size = view.getUint32(at + 4, true);
        if (id === 'fmt ') {
            fmt = { format: view.getUint16(at + 8, true), channels: view.getUint16(at + 10, true), rate: view.getUint32(at + 12, true), bits: view.getUint16(at + 22, true) };
            const ok = fmt.channels === 1 && fmt.rate === RATE && ((fmt.format === 1 && fmt.bits === 16) || (fmt.format === 3 && fmt.bits === 32));
            if (!ok) throw new Error(`expected 16 kHz mono 16-bit or float WAV, got ${JSON.stringify(fmt)}`);
        } else if (id === 'data' && fmt) {
            const bytes = fmt.bits / 8;
            const n = Math.floor(Math.min(size, buf.length - at - 8) / bytes);
            const pcm = new Float32Array(n);
            for (let i = 0; i < n; i++) pcm[i] = fmt.format === 3 ? view.getFloat32(at + 8 + 4 * i, true) : view.getInt16(at + 8 + 2 * i, true) / 0x8000;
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

// Reads a .tar.gz over HTTP one member at a time, so it can stop as soon as it has what it needs.
async function* tarMembers(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const source = Readable.fromWeb(res.body);
    const gunzip = source.pipe(createGunzip());
    source.on('error', (e) => gunzip.destroy(e)); // a download error ends the loop below with that error
    let buf = Buffer.alloc(0);
    let longName = null;
    try {
        for await (const chunk of gunzip) {
            buf = buf.length ? Buffer.concat([buf, chunk]) : chunk;
            while (buf.length >= 512) {
                const header = buf.subarray(0, 512);
                if (header.every((b) => b === 0)) return;
                const size = parseInt(header.toString('latin1', 124, 136).replace(/\0.*$/s, '').trim() || '0', 8);
                const need = 512 + Math.ceil(size / 512) * 512;
                if (buf.length < need) break;
                const type = String.fromCharCode(header[156]);
                const body = buf.subarray(512, 512 + size);
                const name = longName ?? header.toString('utf8', 0, 100).replace(/\0.*$/s, '');
                longName = null;
                if (type === 'L') longName = body.toString('utf8').replace(/\0.*$/s, '');
                else if (type === '0' || type === '\0') yield { name, body: Buffer.from(body) };
                buf = buf.subarray(need);
            }
        }
    } finally {
        // Stop downloading the rest of the archive.
        source.unpipe(gunzip);
        source.destroy();
        gunzip.destroy();
    }
}

// FLEURS test.tsv: id, file name, raw transcription, normalised transcription, characters, samples, gender.
async function fleursPicks(lang, wanted) {
    const tsv = await readFile(await download(hf(FLEURS, `data/${lang}/test.tsv`), join(cache, `fleurs_${lang}_test.tsv`)), 'utf8');
    const meta = new Map();
    for (const line of tsv.split('\n')) {
        const cols = line.split('\t');
        if (cols.length < 7) continue;
        meta.set(cols[1], { text: cols[2], samples: Number(cols[cols.length - 2]), gender: cols[cols.length - 1].trim() });
    }
    const picks = new Map();
    const skipped = [];
    for (const g of wanted) {
        try {
            const file = join(cache, `fleurs_${lang}_${g}.v3.json`); // v3: with the MIN_SPREAD and MIN_SELF_SI_SNR rules
            picks.set(g, JSON.parse(await readFile(file, 'utf8')));
        } catch {}
    }
    if (picks.size < wanted.length) {
        for await (const { name, body } of tarMembers(hf(FLEURS, `data/${lang}/audio/test.tar.gz`))) {
            const file = name.split('/').pop();
            const m = meta.get(file);
            if (!m || picks.has(m.gender) || !wanted.includes(m.gender)) continue;
            const seconds = m.samples / RATE;
            if (seconds < MIN_LEN || seconds > MAX_LEN) continue;
            const pcm = readWav(body);
            const spread = spreadDb(pcm);
            if (spread < MIN_SPREAD) {
                skipped.push({ file, gender: m.gender, reason: `quiet frames only ${spread.toFixed(1)} dB below loud ones` });
                continue;
            }
            const self = await selfSiSnr(pcm);
            if (self < MIN_SELF_SI_SNR) {
                skipped.push({ file, gender: m.gender, reason: `changed by the model with no noise added (SI-SNR ${self.toFixed(1)} dB)` });
                continue;
            }
            const pick = { file, text: m.text, gender: m.gender, seconds, spread_db: +spread.toFixed(1), self_si_snr_db: +self.toFixed(1), skipped_before: [...skipped] };
            await writeFile(join(cache, `fleurs_${lang}_${file}`), body);
            await writeFile(join(cache, `fleurs_${lang}_${m.gender}.v3.json`), JSON.stringify(pick));
            picks.set(m.gender, pick);
            if (picks.size === wanted.length) break;
        }
    }
    for (const g of wanted) if (!picks.has(g)) throw new Error(`FLEURS ${lang}: no ${g} utterance of ${MIN_LEN}-${MAX_LEN} s`);
    for (const pick of picks.values()) pick.pcm = readWav(await readFile(join(cache, `fleurs_${lang}_${pick.file}`)));
    return picks;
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
    const step = RATE / 2 / FRAME;
    let best = null;
    for (let f = (MIN_START * RATE) / FRAME; f + span <= active.length; f += step) {
        let count = 0;
        for (let k = f; k < f + span; k++) count += active[k];
        if (!best || count > best.count) best = { start: f * FRAME, count };
    }
    return best.start;
}

const energy = (x) => x.reduce((a, v) => a + v * v, 0);
const peakDb = (x) => 20 * Math.log10(x.reduce((m, v) => Math.max(m, Math.abs(v)), 0));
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

// SI-SNR of the model's output against its input for a sentence with no noise added, at the mixing level
// and after the same lead-in.
async function selfSiSnr(pcm) {
    const gain = 10 ** (SPEECH_RMS / 20) / Math.sqrt(energy(pcm) / pcm.length);
    const lead = LEAD_IN * RATE;
    const x = new Float32Array(lead + pcm.length + MARGIN * RATE);
    x.set(pcm.map((v) => v * gain), lead);
    const y = await denoiseArray(x);
    return siSnr(y.slice(lead, lead + pcm.length), x.slice(lead, lead + pcm.length));
}

// Denoise the whole noisy signal (as a stream would see it), cut [start, end) from noisy, denoised and clean,
// write the pair and return its manifest entry.
async function finish(entry, noisy, clean, start, end) {
    const denoised = await denoiseArray(noisy);
    const cut = (x) => fade(x.slice(start, end));
    const [n, d, c] = [cut(noisy), cut(denoised), cut(clean)];
    if (peakDb(n) > -0.5 || peakDb(d) > -0.5) throw new Error(`${entry.name}: too close to clipping`);
    await writeFile(join(OUT, `${entry.name}-noisy.wav`), writeWav16(n));
    await writeFile(join(OUT, `${entry.name}-denoised.wav`), writeWav16(d));
    return {
        ...entry,
        seconds: +(n.length / RATE).toFixed(2),
        si_snr_db: { noisy: +siSnr(n, c).toFixed(1), denoised: +siSnr(d, c).toFixed(1) },
    };
}

await mkdir(cache, { recursive: true });
await mkdir(OUT, { recursive: true });
const manifest = [];

const noiseOf = new Map();
for (const clip of CEVA_CLIPS) {
    const noisy = await ceva(`Noisy/${clip.id}_noisy.wav`);
    const clean = await ceva(`Clean/${clip.id}_clean.wav`);
    if (noisy.length !== clean.length) throw new Error(`${clip.id}: noisy and clean differ in length`);
    noiseOf.set(clip.id, noisy.map((v, i) => v - clean[i]));
    const start = pickWindow(clean);
    manifest.push(await finish({
        name: clip.name, language: clip.language, scene: clip.scene, snr_db: 5,
        source: `${CEVA.repo}@${CEVA.rev.slice(0, 7)}: Noisy/${clip.id}_noisy.wav, ${start / RATE}-${start / RATE + SECONDS} s`,
    }, noisy, clean, start, start + SECONDS * RATE));
}

for (const lang of ['en_us', 'hi_in']) {
    const mixes = FLEURS_MIXES.filter((m) => m.lang === lang);
    const picks = await fleursPicks(lang, mixes.map((m) => m.gender));
    for (const mix of mixes) {
        const pick = picks.get(mix.gender);
        const speechGain = 10 ** (SPEECH_RMS / 20) / Math.sqrt(energy(pick.pcm) / pick.pcm.length);
        const speech = pick.pcm.map((v) => v * speechGain);
        const lead = LEAD_IN * RATE;
        const total = lead + speech.length + MARGIN * RATE;
        const noiseFrom = mix.noiseAt * RATE;
        const noise = noiseOf.get(mix.noise).slice(noiseFrom, noiseFrom + total);
        if (noise.length < total) throw new Error(`${mix.name}: not enough noise`);
        const noiseGain = Math.sqrt(energy(speech) / (energy(noise.subarray(lead, lead + speech.length)) * 10 ** (MIX_SNR / 10)));
        const clean = new Float32Array(total);
        clean.set(speech, lead);
        const noisy = clean.map((v, i) => v + noise[i] * noiseGain);
        manifest.push(await finish({
            name: mix.name, language: mix.language, scene: mix.scene, snr_db: MIX_SNR,
            source: `${FLEURS.repo}@${FLEURS.rev.slice(0, 7)}: data/${lang}/audio/test.tar.gz, ${pick.file} (${pick.gender.toLowerCase()} speaker), mixed with ${mix.scene} noise from ${CEVA.repo} ${mix.noise}, ${mix.noiseAt}-${mix.noiseAt + total / RATE} s`,
            text: pick.text,
            skipped: pick.skipped_before.filter((s) => s.gender === pick.gender).map(({ file, reason }) => ({ file, reason })),
        }, noisy, clean, lead - MARGIN * RATE, total));
    }
}

await writeFile(join(OUT, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);
for (const m of manifest) console.log(`${m.name.padEnd(20)} ${m.seconds} s  SI-SNR ${m.si_snr_db.noisy} -> ${m.si_snr_db.denoised} dB`);
