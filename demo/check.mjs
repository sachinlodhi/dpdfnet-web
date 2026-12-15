// Drive the demo in headless Chrome and print what it shows. Not part of `npm test`: it needs
// Google Chrome installed, the models in models/, and playwright-core:
//   npm i --no-save playwright-core@1.65.1 && node demo/check.mjs
// What it checks:
//   - The file A/B for both models: the cleaned audio matches Node's denoiseFile (both as 16-bit),
//     and the original and cleaned audio line up (cross-correlation lag 0).
//   - An 8 s microphone recording, using Chrome's fake capture device playing the fixture.
//   - createDenoiser with every URL option given as a page-relative path, and reset() while chunks
//     are in flight: the output after reset() equals a fresh denoiser's.
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const repo = process.argv[2] ?? fileURLToPath(new URL('../', import.meta.url));
const port = Number(process.env.PORT ?? 8600);
const url = `http://127.0.0.1:${port}/demo/`;
const wavPath = `${repo}/fixtures/noisy_voices.wav`;
const { denoiseFile } = await import(`${repo}/src/node.js`);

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

const server = spawn(process.execPath, ['demo/server.mjs'], { cwd: repo, env: { ...process.env, PORT: String(port) }, stdio: ['ignore', 'pipe', 'inherit'] });
await new Promise((resolve) => server.stdout.once('data', resolve));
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

    for (const variant of ['qint8', 'fp32']) {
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

    // Paths relative to the page (base "/"), so they only work if resolved on the page, not in the worker.
    results.optionsAndReset = await page.evaluate(async () => {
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
    server.kill();
}
console.log(JSON.stringify(results, null, 1));
