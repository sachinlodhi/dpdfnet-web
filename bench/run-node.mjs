// node bench/run-node.mjs [--reps 3]   -> bench/results/node.json
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const reps = Number(process.argv[process.argv.indexOf('--reps') + 1]) || 3;
const child = (cfg) => {
    const r = spawnSync(process.execPath, [path.join(here, 'node-child.mjs'), JSON.stringify(cfg)], { encoding: 'utf8', maxBuffer: 1 << 26 });
    const line = r.stdout.split('\n').find((l) => l.startsWith('@@'));
    if (!line) throw new Error(`child failed: ${r.stderr.slice(0, 500)}`);
    return JSON.parse(line.slice(2));
};

const machine = {
    cpu: os.cpus()[0].model, logicalCores: os.cpus().length, ramGB: +(os.totalmem() / 2 ** 30).toFixed(1),
    os: `${os.type()} ${os.release()}`, node: process.version, loadavgAtStart: os.loadavg(),
};
const configs = [
    ...[1, 2, 4, 10].map((T) => ({ variant: 'fp32', T })),
    { variant: 'qint8', T: 10 },
];
const out = { machine, reps, speed: [], load: [], delay: [] };
for (const c of configs) {
    const runs = [];
    for (let r = 0; r < reps; r++) runs.push(child({ mode: 'speed', threads: 1, ...c }));
    out.speed.push({ ...c, threads: 1, runs });
    const m = runs.map((x) => x.result.total.median);
    console.log(`${c.variant} T=${c.T}: median total ms per run`, m.map((v) => v.toFixed(2)).join(' / '));
}
for (const variant of ['fp32', 'qint8']) {
    const runs = [];
    for (let r = 0; r < reps + 2; r++) runs.push(child({ mode: 'load', threads: 1, variant }));
    out.load.push({ variant, runs });
    console.log(`${variant} load cold`, runs.map((x) => x.firstCreateMs.toFixed(0)).join(' / '));
}
for (const c of [{ variant: 'fp32', T: 10 }, { variant: 'fp32', T: 1 }, { variant: 'qint8', T: 10 }]) {
    out.delay.push(child({ mode: 'delay', threads: 1, ...c }));
}
// extra: does a thread count above 1 do anything in Node's ort-web?
out.threadsExtra = [];
for (const threads of [2, 4]) {
    try { out.threadsExtra.push({ threads, T: 10, variant: 'fp32', run: child({ mode: 'speed', threads, variant: 'fp32', T: 10 }) }); }
    catch (e) { out.threadsExtra.push({ threads, error: String(e).slice(0, 300) }); }
}
out.machine.loadavgAtEnd = os.loadavg();
fs.mkdirSync(path.join(here, 'results'), { recursive: true });
fs.writeFileSync(path.join(here, 'results/node.json'), JSON.stringify(out, null, 1));
console.log('wrote bench/results/node.json');
