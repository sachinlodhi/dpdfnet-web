// node bench/sizes.mjs   -> bench/results/sizes.json  (raw / gzip -9 / brotli -11 sizes)
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const dist = path.join(here, 'node_modules/onnxruntime-web/dist');
const size = (f) => {
    const b = fs.readFileSync(f);
    return { file: path.relative(root, f), raw: b.length,
        gzip: zlib.gzipSync(b, { level: 9 }).length,
        brotli: zlib.brotliCompressSync(b, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11, [zlib.constants.BROTLI_PARAM_SIZE_HINT]: b.length } }).length };
};
const total = (rows) => rows.reduce((a, r) => ({ raw: a.raw + r.raw, gzip: a.gzip + r.gzip, brotli: a.brotli + r.brotli }), { raw: 0, gzip: 0, brotli: 0 });
const list = (dir, re) => fs.readdirSync(dir).filter((f) => re.test(f)).sort().map((f) => size(path.join(dir, f)));

const out = {
    ortVersion: JSON.parse(fs.readFileSync(path.join(here, 'node_modules/onnxruntime-web/package.json'), 'utf8')).version,
    models: list(path.join(root, 'models'), /\.(onnx|json)$/),
    ortWasmLoaded: size(path.join(dist, 'ort-wasm-simd-threaded.wasm')),
    ortGlueLoaded: [size(path.join(dist, 'ort-wasm-simd-threaded.mjs')), size(path.join(dist, 'ort.wasm.min.mjs'))],
    ortOtherBuildsForComparison: ['ort-wasm-simd-threaded.jsep.wasm', 'ort-wasm-simd-threaded.asyncify.wasm', 'ort-wasm-simd-threaded.jspi.wasm'].map((f) => size(path.join(dist, f))),
    src: list(path.join(root, 'src'), /\.js$/),
};
out.srcTotal = total(out.src);
out.modelsOnnx = out.models.filter((m) => m.file.endsWith('.onnx'));
fs.mkdirSync(path.join(here, 'results'), { recursive: true });
fs.writeFileSync(path.join(here, 'results/sizes.json'), JSON.stringify(out, null, 1));
console.table([...out.models, out.ortWasmLoaded, ...out.ortGlueLoaded, ...out.src, { file: 'src total', ...out.srcTotal }].map((r) => ({ file: r.file, raw: r.raw, gzip: r.gzip, brotli: r.brotli })));
