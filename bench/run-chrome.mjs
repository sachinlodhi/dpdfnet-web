// node bench/run-chrome.mjs [--reps 3]   -> bench/results/chrome.json
// Serves the repo from tiny static servers, drives headless Chrome (own temp profile) with playwright-core.
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const reps = Number(process.argv[process.argv.indexOf('--reps') + 1]) || 3;
const MOUNTS = { '/bench/': here, '/src/': path.join(root, 'src'), '/models/': path.join(root, 'models'), '/fixtures/': path.join(root, 'fixtures'),
    '/ort/': path.join(here, 'node_modules/onnxruntime-web/dist') };
const TYPES = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.html': 'text/html', '.wasm': 'application/wasm', '.json': 'application/json' };
const served = []; // every request, so we know which wasm actually loaded

// Two servers: one plain, one cross-origin isolated (COOP/COEP on every response, which a dedicated
// worker script also needs). The plain one is a real non-isolated origin.
const makeServer = (iso) => http.createServer((req, res) => {
    const url = new URL(req.url, 'http://x');
    const mount = Object.keys(MOUNTS).find((m) => url.pathname.startsWith(m));
    const file = mount && path.join(MOUNTS[mount], decodeURIComponent(url.pathname.slice(mount.length)));
    if (!file || !file.startsWith(MOUNTS[mount]) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404).end(); return; }
    const body = fs.readFileSync(file);
    served.push({ url: url.pathname, bytes: body.length });
    const h = { 'Content-Type': TYPES[path.extname(file)] ?? 'application/octet-stream', 'Cache-Control': 'public, max-age=3600', 'Cross-Origin-Resource-Policy': 'same-origin' };
    if (iso) { h['Cross-Origin-Opener-Policy'] = 'same-origin'; h['Cross-Origin-Embedder-Policy'] = 'require-corp'; }
    res.writeHead(200, h).end(body);
});
const servers = { plain: makeServer(false), iso: makeServer(true) };
const ports = {};
let next = 8500;
for (const [k, srv] of Object.entries(servers)) {
    await new Promise((resolve) => {
        const tryListen = () => { srv.once('error', () => { next++; tryListen(); }); srv.listen(next, '127.0.0.1', () => { ports[k] = next++; resolve(); }); };
        tryListen();
    });
}
console.log('static servers on', ports);

const results = { speed: [], load: [], threads: [] };
let browser;
const launch = async () => { browser = await chromium.launch({ channel: 'chrome', headless: true }); return browser; };
async function page(iso) {
    const p = await browser.newPage();
    p.on('pageerror', (e) => console.log('pageerror', e.message));
    await p.goto(`http://127.0.0.1:${iso ? ports.iso : ports.plain}/bench/chrome-page.html`);
    return p;
}
const run = (p, cfg) => p.evaluate((c) => window.runCfg(c), cfg);
const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];

try {
    await launch();
    const version = browser.version();
    const machine = { cpu: os.cpus()[0].model, logicalCores: os.cpus().length, ramGB: +(os.totalmem() / 2 ** 30).toFixed(1), os: `${os.type()} ${os.release()}`,
        node: process.version, chrome: version, playwrightCore: '1.65.1', loadavgAtStart: os.loadavg() };
    await browser.close();
    const configs = [...[1, 2, 4, 10].map((T) => ({ variant: 'fp32', T })), { variant: 'qint8', T: 10 }];

    // Speed: fresh browser per rep so each rep has its own temp profile; one fresh worker per configuration.
    // thread plans: [iso, threads, configs]
    const plans = [[false, 1, configs], [true, 1, configs],
        [true, 2, configs], [true, 4, configs]];
    for (const [iso, threads, cfgs] of plans) for (const c of cfgs) results.speed.push({ iso, threads, ...c, runs: [] });
    for (let r = 0; r < reps; r++) {
        for (const [iso, threads, cfgs] of plans) {
            await launch();
            const p = await page(iso);
            for (const c of cfgs) {
                const res = await run(p, { mode: 'speed', threads, ...c });
                if (res.error) { console.log('ERR', iso, threads, c, res.error.slice(0, 400)); continue; }
                results.speed.find((x) => x.iso === iso && x.threads === threads && x.variant === c.variant && x.T === c.T).runs.push(res);
            }
            await browser.close();
        }
        console.log('speed rep', r + 1, 'done');
    }
    for (const s of results.speed) console.log(`iso=${s.iso} threads=${s.threads} ${s.variant} T=${s.T}: median total ms`, s.runs.map((x) => x.result.total.median.toFixed(2)).join(' / '), s.runs[0]?.crossOriginIsolated);

    // Load: cold = first worker in a brand-new browser (empty cache); warm = a second worker with the HTTP cache filled;
    // hot = repeated create() inside one worker.
    for (const variant of ['fp32', 'qint8']) {
        const reps_ = [];
        for (let r = 0; r < reps + 2; r++) {
            await launch();
            const p = await page(false);
            served.length = 0;
            const cold = await run(p, { mode: 'load', threads: 1, variant, T: 10 });
            const coldServed = served.slice();
            const warm = await run(p, { mode: 'load', threads: 1, variant, T: 10 });
            reps_.push({ cold, warm, coldServed });
            await browser.close();
        }
        results.load.push({ variant, reps: reps_ });
        console.log(variant, 'load cold', reps_.map((x) => x.cold.firstCreateMs.toFixed(0)).join('/'), 'warm', reps_.map((x) => x.warm.firstCreateMs.toFixed(0)).join('/'));
    }
    results.machine = machine;
    results.machine.loadavgAtEnd = os.loadavg();
    fs.mkdirSync(path.join(here, 'results'), { recursive: true });
    fs.writeFileSync(path.join(here, 'results/chrome.json'), JSON.stringify(results, null, 1));
    console.log('wrote bench/results/chrome.json');
} finally {
    try { await browser?.close(); } catch {}
    for (const srv of Object.values(servers)) srv.close();
}
