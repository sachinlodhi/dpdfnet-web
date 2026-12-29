// Check the model files in models/ against the sha256 values in models/dpdfnet.json. The 8-bit
// model ships in the npm package, so it must be present (this runs before `npm publish`).
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';

const dir = new URL('../models/', import.meta.url);
const info = JSON.parse(readFileSync(new URL('dpdfnet.json', dir), 'utf8'));
const REQUIRED = 'qint8';
let ok = true;
for (const [variant, { file, sha256 }] of Object.entries(info.models)) {
    const url = new URL(file, dir);
    if (!existsSync(url)) {
        console.log(`${file}: missing${variant === REQUIRED ? ' (required: it ships in the package)' : ''}`);
        ok &&= variant !== REQUIRED;
        continue;
    }
    const match = createHash('sha256').update(readFileSync(url)).digest('hex') === sha256;
    console.log(`${file}: ${match ? 'sha256 matches' : 'sha256 DOES NOT MATCH dpdfnet.json'}`);
    ok &&= match;
}
if (!ok) {
    console.error('Download the 8-bit model from the demo site, or run scripts/export_model.py (see README, "Models").');
    process.exit(1);
}
