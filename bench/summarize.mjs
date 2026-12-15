// node bench/summarize.mjs  -> prints markdown tables from bench/results/*.json
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const load = (f) => JSON.parse(fs.readFileSync(path.join(here, 'results', f), 'utf8'));
const node = load('node.json'), chrome = load('chrome.json');
const med = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
const f = (v, d = 2) => Number(v).toFixed(d);
const range = (a, d = 2) => `${f(Math.min(...a), d)}-${f(Math.max(...a), d)}`;
const mb = (b) => (b / 2 ** 20).toFixed(1);

function speedRows(list, label) {
    const rows = [];
    for (const s of list) {
        const runs = s.runs; if (!runs.length) continue;
        const pick = (k, q) => runs.map((r) => r.result[k][q]);
        const total = med(pick('total', 'median'));
        const T = s.T, chunkMs = T * 10;
        rows.push(`| ${label(s)} | ${s.variant} | ${T} | ${f(total)} (${range(pick('total', 'median'))}) | ${f(med(pick('total', 'p95')))} | ${f(total / chunkMs, 3)} | ${f(med(pick('model', 'median')))} | ${f(med(pick('dsp', 'median')))} | ${f(100 * med(runs.map((r) => r.result.dspShareOfMeanTotal)), 0)}% | ${f(med(pick('prepare', 'median')))} / ${f(med(pick('finish', 'median')))} |`);
    }
    return rows.join('\n');
}
const head = '| setup | model | T | median ms/chunk (range of run medians) | p95 ms | RTF | model ms (median) | DSP ms (median) | DSP share of mean total | prepare / finish ms |\n|---|---|---|---|---|---|---|---|---|---|';
console.log('### Node, 1 thread (' + node.reps + ' fresh processes per row; each run = warm-up 60 + 400-1500 chunks)\n' + head + '\n' + speedRows(node.speed, () => 'Node'));
console.log('\n### Chrome ' + chrome.machine.chrome + ' headless, worker (' + chrome.speed[0].runs.length + ' fresh browsers per row)\n' + head);
console.log(speedRows(chrome.speed, (s) => `Chrome ${s.iso ? 'isolated' : 'plain'}, ${s.threads} thr`));

console.log('\n### Session load (ms)');
console.log('| where | model | cold (median, range) | warm / hot (median, range) |\n|---|---|---|---|');
for (const l of node.load) {
    const cold = l.runs.map((r) => r.firstCreateMs), warm = l.runs.flatMap((r) => r.warmCreateMs);
    console.log(`| Node (cold = fresh process, includes wasm compile; hot = later create in same process) | ${l.variant} | ${f(med(cold), 0)} (${range(cold, 0)}) | ${f(med(warm), 0)} (${range(warm, 0)}) |`);
}
for (const l of chrome.load) {
    const cold = l.reps.map((r) => r.cold.firstCreateMs), warm = l.reps.map((r) => r.warm.firstCreateMs), hot = l.reps.flatMap((r) => r.cold.hotCreateMs);
    console.log(`| Chrome worker, cold = new browser, empty cache | ${l.variant} | ${f(med(cold), 0)} (${range(cold, 0)}) | - |`);
    console.log(`| Chrome worker, warm = 2nd worker, HTTP cache filled | ${l.variant} | - | ${f(med(warm), 0)} (${range(warm, 0)}) |`);
    console.log(`| Chrome worker, hot = repeat create in one worker | ${l.variant} | - | ${f(med(hot), 0)} (${range(hot, 0)}) |`);
    const imp = l.reps.map((r) => r.cold.importMs), fet = l.reps.map((r) => r.cold.fetchModelAndInfoMs);
    console.log(`|   (cold extras: import ort ${f(med(imp), 0)} ms, fetch model+json from localhost ${f(med(fet), 0)} ms) | ${l.variant} | | |`);
}

console.log('\n### Memory after creating the session');
console.log('| where | model | wasm heap | JS heap used | process RSS delta |\n|---|---|---|---|---|');
for (const l of node.load) {
    const r = l.runs[0];
    console.log(`| Node | ${l.variant} | ${mb(r.memAfterCreate.wasmHeap)} MB | ${mb(r.memAfterCreate.heapUsed)} MB (external ${mb(r.memAfterCreate.external)} MB) | +${mb(r.memAfterCreate.rss - r.memBeforeCreate.rss)} MB |`);
}
for (const l of chrome.load) {
    const r = l.reps.map((x) => x.cold);
    console.log(`| Chrome worker | ${l.variant} | ${mb(med(r.map((x) => x.wasmHeapAfterCreate)))} MB | ${r[0].heapAfterCreate ? mb(med(r.map((x) => x.heapAfterCreate.used))) + ' MB' : 'n/a'} | n/a |`);
}
const sr = chrome.speed.find((s) => !s.iso && s.variant === 'fp32' && s.T === 10).runs[0];
console.log(`\nChrome after 460 chunks (fp32 T=10): wasm heap ${mb(sr.wasmHeapAfterRun)} MB, JS heap ${sr.heapAfterRun ? mb(sr.heapAfterRun.used) + ' MB' : 'n/a (performance.memory is not exposed in workers)'}`);
const nr = node.speed.find((s) => s.variant === 'fp32' && s.T === 10).runs[0];
console.log(`Node after run (fp32 T=10): wasm heap ${mb(nr.memAfterRun.wasmHeap)} MB, rss ${mb(nr.memAfterRun.rss)} MB`);

console.log('\n### Threads in Node (T=10 fp32): ' + node.threadsExtra.map((t) => t.error ? `${t.threads}thr error` : `${t.threads}thr ${f(t.run.result.total.median)} ms`).join(', '));
console.log('\n### Stream delay measured (whitened xcorr of output vs input)');
for (const d of node.delay) console.log(`- ${d.cfg.variant} T=${d.cfg.T}: ${d.lagSamples} samples = ${d.lagMs} ms; per second ${JSON.stringify(d.lagPerSecond)}; vs Python ${f(d.snrVsPythonDb, 1)} dB`);
console.log('\nMachine:', JSON.stringify(node.machine), JSON.stringify(chrome.machine));
console.log('\nChrome crossOriginIsolated flags:', [...new Set(chrome.speed.map((s) => `${s.iso}:${s.runs[0]?.crossOriginIsolated}:${s.runs[0]?.hasSAB}`))].join(' '));
console.log('wasm served in Chrome (cold load):', JSON.stringify(chrome.load[0].reps[0].coldServed.filter((x) => x.url.startsWith('/ort/'))));
