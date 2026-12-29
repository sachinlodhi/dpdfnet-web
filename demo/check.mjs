// Drive the demo in headless Chrome and print what it shows. Not part of `npm test`: it needs
// Google Chrome installed, the models in models/, and playwright-core:
//   npm i --no-save playwright-core@1.65.1 && node demo/check.mjs
// With DEMO_URL=https://.../demo/ it checks that page instead of a local server, and runs only the
// microphone checks (the hosted site has only the 8-bit model).
// What it checks:
//   - The file A/B for both models: the cleaned audio matches Node's denoiseFile (both as 16-bit),
//     and the original and cleaned audio line up (cross-correlation lag 0).
//   - An 8 s microphone recording, using Chrome's fake capture device playing the fixture.
//   - createDenoiser with every URL option given as a page-relative path, and reset() while chunks
//     are in flight: the output after reset() equals a fresh denoiser's.
//   - Live mode, also on the fake microphone: every piece is scheduled 0.1 s after the previous one
//     and ahead of the playhead; what is scheduled is exactly the microphone piece (original) or
//     matches Node's denoiseArray of the microphone input (cleaned); there is sound on cleaned and
//     original and none on off; both lanes of the picture are drawn; Stop ends the microphone track
//     and closes the audio context.
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const repo = process.argv[2] ?? fileURLToPath(new URL('../', import.meta.url));
const port = Number(process.env.PORT ?? 8600);
const url = process.env.DEMO_URL ?? `http://127.0.0.1:${port}/demo/`;
const wavPath = `${repo}/fixtures/noisy_voices.wav`;
const { denoiseFile, denoiseArray } = await import(`${repo}/src/node.js`);
const hosted = process.env.DEMO_URL;

/** Read a 16-bit mono WAV the page made (a blob URL on an <audio> element) as numbers. */
const pageWav = (page, id) =>
    page.evaluate(async (id) => {
        const v = new DataView(await (await fetch(document.getElementById(id).src)).arrayBuffer());
        return Array.from({ length: (v.byteLength - 44) / 2 }, (_, i) => v.getInt16(44 + i * 2, true) / 0x7fff);
    }, id);

/** Lag (samples) at which `b` best matches `a`, from the cross-correlation of first differences. */
function lag(a, b, range = 1600) {
    const d = (x) => x.map((v, i) => (i ? v - x[i - 1] : 0));
    const x = d(a);
    const y = d(b);
    let best = [0, -Infinity];
    for (let l = -range; l <= range; l++) {
        let s = 0;
        for (let i = Math.max(0, -l); i < x.length && i + l < y.length; i++) s += x[i] * y[i + l];
        if (s > best[1]) best = [l, s];
    }
    return best[0];
}

/** Largest difference and SNR of `got` against `want`. */
function compare(got, want) {
    let maxDiff = 0;
    let err = 0;
    let sig = 0;
    for (let i = 0; i < want.length; i++) {
        const d = got[i] - want[i];
        maxDiff = Math.max(maxDiff, Math.abs(d));
        err += d * d;
        sig += want[i] * want[i];
    }
    return { maxDiff, snrDb: Number((10 * Math.log10(sig / Math.max(err, 1e-30))).toFixed(1)) };
}

const settle = (page, id, pattern, timeout) =>
    page.waitForFunction(([id, p]) => new RegExp(p).test(document.getElementById(id).innerHTML), [id, pattern], { timeout });

// Watches the page's audio from outside, so the demo carries no test code: the microphone pieces
// the worklet posts, every buffer scheduled for playback, the stream and the audio context, and an
// analyser on the gain node that feeds the speakers.
const TAP = () => {
    window.__tap = { inputs: [], starts: [], analyser: null, wide: null, stream: null, context: null };
    const desc = Object.getOwnPropertyDescriptor(MessagePort.prototype, 'onmessage');
    Object.defineProperty(MessagePort.prototype, 'onmessage', {
        configurable: true,
        get() { return desc.get.call(this); },
        set(fn) {
            desc.set.call(this, fn && ((e) => {
                if (e.data instanceof Float32Array && e.data.length === 1600) window.__tap.inputs.push(e.data.slice());
                return fn(e);
            }));
        },
    });
    const start = AudioBufferSourceNode.prototype.start;
    AudioBufferSourceNode.prototype.start = function (when, ...rest) {
        window.__tap.context = this.context;
        window.__tap.starts.push({ when, now: this.context.currentTime, data: this.buffer.getChannelData(0).slice() });
        return start.call(this, when, ...rest);
    };
    const connect = AudioNode.prototype.connect;
    AudioNode.prototype.connect = function (target, ...rest) {
        if (this instanceof GainNode && target === this.context.destination) {
            const analyser = this.context.createAnalyser();
            analyser.fftSize = 2048;
            connect.call(this, analyser);
            window.__tap.analyser = analyser;
            const wide = this.context.createAnalyser(); // the last 2 s of what was played, at 16 kHz
            wide.fftSize = 32768;
            connect.call(this, wide);
            window.__tap.wide = wide;
        }
        return connect.call(this, target, ...rest);
    };
    const gum = MediaDevices.prototype.getUserMedia;
    MediaDevices.prototype.getUserMedia = async function (...args) {
        const stream = await gum.apply(this, args);
        window.__tap.stream = stream;
        return stream;
    };
};

/** Loudest RMS (dBFS) the analyser sees over about a second. */
const loudness = (page) =>
    page.evaluate(async () => {
        const a = window.__tap.analyser;
        const buf = new Float32Array(a.fftSize);
        let best = 0;
        for (let i = 0; i < 10; i++) {
            a.getFloatTimeDomainData(buf);
            best = Math.max(best, Math.sqrt(buf.reduce((s, v) => s + v * v, 0) / buf.length));
            await new Promise((r) => setTimeout(r, 100));
        }
        return Number((20 * Math.log10(best + 1e-12)).toFixed(1));
    });

/** SNR (dB) of `got` against `want`, both arrays of equal length. */
const snr = (got, want) => {
    let e = 0;
    let s = 0;
    for (let i = 0; i < want.length; i++) {
        e += (got[i] - want[i]) ** 2;
        s += want[i] ** 2;
    }
    return 10 * Math.log10(s / Math.max(e, 1e-30));
};

let server = null;
if (!hosted) {
    server = spawn(process.execPath, ['demo/server.mjs'], { cwd: repo, env: { ...process.env, PORT: String(port) }, stdio: ['ignore', 'pipe', 'inherit'] });
    await new Promise((resolve) => server.stdout.once('data', resolve));
}
const browser = await chromium.launch({
    channel: 'chrome',
    headless: true,
    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-audio-capture=${wavPath}`],
});
const results = {};
try {
    const page = await browser.newPage();
    page.on('console', (m) => m.type() === 'error' && console.log('[console]', m.text()));
    page.on('pageerror', (e) => console.log('[pageerror]', e.message));

    for (const variant of hosted ? [] : ['qint8', 'fp32']) {
        await page.goto(url);
        await page.selectOption('#variant', variant);
        await page.click('#load');
        await settle(page, 'status', 'Loaded|err', 30000);
        await page.setInputFiles('#file', wavPath);
        await settle(page, 'fileStats', 'real time|err', 60000);
        const original = await pageWav(page, 'fileIn');
        const cleaned = await pageWav(page, 'fileOut');
        const node = Array.from(await denoiseFile(wavPath, { variant }), (v) => Math.round(Math.max(-1, Math.min(1, v)) * 0x7fff) / 0x7fff);
        results[variant] = {
            status: await page.textContent('#status'),
            stats: await page.textContent('#fileStats'),
            vsNode16bit: compare(cleaned, node),
            abLag: lag(original, cleaned),
        };
    }

    await page.goto(url);
    await page.click('#load');
    await settle(page, 'status', 'Loaded|err', 30000);
    await page.click('#record');
    await settle(page, 'micStats', '8 s recorded|err', 40000);
    results.mic = { stats: await page.textContent('#micStats'), abLag: lag(await pageWav(page, 'micIn'), await pageWav(page, 'micOut')) };

    results.live = await checkLive(await browser.newPage());

    // Paths relative to the page (base "/"), so they only work if resolved on the page, not in the worker.
    if (!hosted) results.optionsAndReset = await page.evaluate(async () => {
        const base = document.createElement('base');
        base.href = '/';
        document.head.prepend(base);
        const { createDenoiser } = await import('/src/createDenoiser.js');
        const options = {
            variant: 'fp32',
            infoUrl: 'models/dpdfnet.json',
            modelUrl: 'models/dpdfnet_bt_fp32.onnx',
            wasmPaths: { wasm: 'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm' },
            ortUrl: 'node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs',
        };
        const wait = (ms) => new Promise((r) => setTimeout(r, ms));
        const x = Float32Array.from({ length: 16000 }, (_, i) => 0.3 * Math.sin(i / 7) + 0.1 * Math.sin(i * 1.37));
        const busy = Float32Array.from({ length: 48000 }, (_, i) => 0.2 * Math.sin(i / 3));
        async function clean(before) {
            let pieces = [];
            const d = createDenoiser({ ...options, onAudio: (p) => pieces.push(p) });
            const ready = await d.ready;
            if (before) {
                d.push(before); // 30 chunks: some are still queued or running when reset() comes
                await wait(30);
                pieces = [];
                d.reset();
            }
            d.push(x);
            while (pieces.reduce((n, p) => n + p.length, 0) < x.length) await wait(10);
            await wait(300); // anything stale would have arrived by now
            d.close();
            return { ready, out: pieces.flatMap((p) => Array.from(p)) };
        }
        const fresh = await clean();
        const afterReset = await clean(busy);
        return {
            ready: fresh.ready,
            samples: [fresh.out.length, afterReset.out.length],
            identical: fresh.out.length === afterReset.out.length && fresh.out.every((v, i) => v === afterReset.out[i]),
        };
    });
} finally {
    await browser.close();
    server?.kill();
}
console.log(JSON.stringify(results, null, 1));

async function checkLive(page) {
    page.on('pageerror', (e) => console.log('[pageerror live]', e.message));
    await page.addInitScript(TAP);
    await page.goto(url);
    await page.click('#liveListen');
    await settle(page, 'liveStats', 'after you speak|err', 30000);
    await page.waitForTimeout(3000);
    const played = await page.evaluate(() => {
        const buf = new Float32Array(window.__tap.wide.fftSize);
        window.__tap.wide.getFloatTimeDomainData(buf);
        return { rate: window.__tap.context.sampleRate, samples: Array.from(buf) };
    });
    const loud = { cleaned: await loudness(page) };
    const shown = { cleaned: await page.textContent('#liveStats') };
    await page.check('input[name="hear"][value="original"]');
    await page.waitForTimeout(1500);
    loud.original = await loudness(page);
    shown.original = await page.textContent('#liveStats');
    await page.check('input[name="hear"][value="off"]');
    await page.waitForTimeout(500);
    loud.off = await loudness(page);
    const lanes = await page.evaluate(() => {
        const c = document.getElementById('liveView');
        const ink = (y) => c.getContext('2d').getImageData(0, y, c.width, c.height / 2).data.reduce((n, v, i) => n + (i % 4 === 3 && v > 0), 0);
        return { original: ink(0), cleaned: ink(c.height / 2) };
    });
    shown.off = await page.textContent('#liveStats');
    await page.click('#liveStop');
    await settle(page, 'liveStats', 'Stopped|err', 10000);
    const tap = await page.evaluate(() => ({
        inputs: window.__tap.inputs.map((a) => Array.from(a)),
        starts: window.__tap.starts.map((s) => ({ when: s.when, now: s.now, data: Array.from(s.data) })),
        trackEnded: window.__tap.stream.getTracks().every((t) => t.readyState === 'ended'),
        contextState: window.__tap.context.state,
    }));
    await page.close();

    // Timing: one start per piece, 0.1 s apart, each still ahead of the playhead when scheduled.
    const gaps = tap.starts.slice(1).map((s, i) => s.when - tap.starts[i].when);
    const offBeat = gaps.filter((g) => Math.abs(g - 0.1) > 1e-6).length;
    const minLeadMs = Math.min(...tap.starts.map((s) => (s.when - s.now) * 1000));

    // Content: an original piece is the microphone piece itself; a cleaned one matches Node on the
    // same microphone input. `shift` is how many pieces came before playback was set up.
    const input = Float32Array.from(tap.inputs.flat());
    const clean = await denoiseArray(input, { variant: 'qint8' });
    const cleanPiece = (k) => (k < 1 ? null : Array.from(clean.subarray(k * 1600 - 800, (k + 1) * 1600 - 800)));
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    let best = { shift: -1, db: -Infinity };
    for (let shift = 0; shift <= 5; shift++) {
        const db = snr(tap.starts.slice(1, 11).flatMap((s) => s.data), Array.from({ length: 10 }, (_, i) => cleanPiece(i + 1 + shift)).flat());
        if (db > best.db) best = { shift, db };
    }
    const kinds = { original: 0, cleaned: 0, neither: 0 };
    const cleanedGot = [];
    const cleanedWant = [];
    tap.starts.forEach((s, i) => {
        const k = i + best.shift;
        if (k < tap.inputs.length && same(s.data, tap.inputs[k])) kinds.original += 1;
        else if (cleanPiece(k) && k < tap.inputs.length) {
            kinds.cleaned += 1;
            cleanedGot.push(...s.data);
            cleanedWant.push(...cleanPiece(k));
        } else kinds.neither += 1;
    });
    // Joins: the 2 s actually played (cleaned setting) must be the scheduled pieces laid end to end,
    // sample for sample; a gap or overlap at any join would show here.
    // Line them up on the loudest 64 samples played (the cleaned audio has stretches of exact zeros,
    // which would match anywhere).
    const stream = tap.starts.flatMap((s) => s.data);
    const w = played.samples;
    let loudest = 0;
    let energy = 0;
    let bestEnergy = -1;
    for (let i = 0; i < w.length; i++) {
        energy += w[i] * w[i] - (i >= 64 ? w[i - 64] * w[i - 64] : 0);
        if (i >= 63 && energy > bestEnergy) [bestEnergy, loudest] = [energy, i - 63];
    }
    let at = -1;
    for (let o = loudest; o + w.length - loudest <= stream.length && at < 0; o++) {
        let k = 0;
        while (k < 64 && stream[o + k] === w[loudest + k]) k++;
        if (k === 64) at = o - loudest;
    }
    const joins = { contextRate: played.rate, found: at >= 0, joinsCovered: 0, mismatched: null, maxDiff: null };
    if (at >= 0) {
        let mismatched = 0;
        let maxDiff = 0;
        w.forEach((v, i) => {
            const d = Math.abs(v - stream[at + i]);
            if (d > 0) mismatched += 1;
            maxDiff = Math.max(maxDiff, d);
        });
        Object.assign(joins, { joinsCovered: Math.floor((at + w.length) / 1600) - Math.ceil(at / 1600), mismatched, maxDiff });
    }

    return {
        stats: shown,
        playedJoins: joins,
        pieces: { captured: tap.inputs.length, scheduled: tap.starts.length, shift: best.shift, ...kinds },
        timing: { offBeat, minLeadMs: Number(minLeadMs.toFixed(1)) },
        cleanedVsNodeDb: Number(snr(cleanedGot, cleanedWant).toFixed(1)),
        loudnessDbfs: loud,
        laneInk: lanes,
        afterStop: { trackEnded: tap.trackEnded, contextState: tap.contextState },
    };
}
