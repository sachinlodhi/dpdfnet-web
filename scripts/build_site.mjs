// Builds the GitHub Pages site: the demo (demo/) and the listening samples (samples/).
//
//   node scripts/build_site.mjs [OUT]          (default: .cache/site)
//
// The site keeps the repository's layout, so the demo's relative paths work unchanged: demo/, src/,
// models/ and samples/. Two differences from the local demo:
//   - onnxruntime-web comes from jsDelivr, pinned to the version in package.json, not node_modules/;
//   - only the 8-bit model is included (3.1 MB), so the demo offers only that one.
// PUBLISHING.md says how to deploy the result.
import { createHash } from 'node:crypto';
import { cp, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const OUT = resolve(process.argv[2] ?? join(ROOT, '.cache', 'site'));
const pkg = JSON.parse(await readFile(join(ROOT, 'package.json'), 'utf8'));
const ORT = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${pkg.dependencies['onnxruntime-web']}/dist/ort.wasm.bundle.min.mjs`;

function replaceOnce(text, from, to, what) {
    if (text.split(from).length !== 2) throw new Error(`demo/index.html: expected exactly one ${what}`);
    return text.replace(from, to);
}

await rm(OUT, { recursive: true, force: true });
await mkdir(join(OUT, 'demo'), { recursive: true });
await mkdir(join(OUT, 'models'), { recursive: true });
await mkdir(join(OUT, 'samples'), { recursive: true });

let page = await readFile(join(ROOT, 'demo', 'index.html'), 'utf8');
page = replaceOnce(page, '"../node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs"', JSON.stringify(ORT), 'import map entry');
page = replaceOnce(page, /\s*<option value="fp32">[^<]*<\/option>/.exec(page)?.[0] ?? '<option value="fp32">', '', 'fp32 option');
await writeFile(join(OUT, 'demo', 'index.html'), page);
await cp(join(ROOT, 'demo', 'demo.js'), join(OUT, 'demo', 'demo.js'));
await cp(join(ROOT, 'src'), join(OUT, 'src'), { recursive: true });

const info = JSON.parse(await readFile(join(ROOT, 'models', 'dpdfnet.json'), 'utf8'));
const entry = Object.values(info.models ?? {}).find((m) => m.file === 'dpdfnet_bt_t10_qint8.onnx');
const model = await readFile(join(ROOT, 'models', 'dpdfnet_bt_t10_qint8.onnx'));
const sha = createHash('sha256').update(model).digest('hex');
if (!entry || entry.sha256 !== sha) throw new Error('models/dpdfnet_bt_t10_qint8.onnx is missing or does not match dpdfnet.json; run npm run check-models');
await cp(join(ROOT, 'models', 'dpdfnet.json'), join(OUT, 'models', 'dpdfnet.json'));
await writeFile(join(OUT, 'models', 'dpdfnet_bt_t10_qint8.onnx'), model);

for (const f of await readdir(join(ROOT, 'samples'))) {
    if (f.endsWith('.wav') || f === 'index.html') await cp(join(ROOT, 'samples', f), join(OUT, 'samples', f));
}

await writeFile(join(OUT, 'index.html'), `<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>dpdfnet-web</title><meta http-equiv="refresh" content="0; url=demo/"></head>
<body><p><a href="demo/">dpdfnet-web demo</a> · <a href="samples/">listening samples</a> · <a href="https://github.com/sachinlodhi/dpdfnet-web">source</a></p></body>
</html>
`);
await writeFile(join(OUT, '.nojekyll'), '');
console.log(`site in ${OUT} (onnxruntime-web from ${ORT})`);
