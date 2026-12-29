// Load an exported model into onnxruntime-web and wrap it as the `run` the core expects.
// Shared by the browser worker and the Node helper; `ort` is passed in, so this file never
// picks a runtime build.
import { HOP } from './dpdfnetCore.js';

/** The entry for `variant` ('qint8' or 'fp32') in dpdfnet.json, or a clear error. */
export function modelEntry(info, variant) {
    const entry = info.models?.[variant];
    if (!entry) throw new Error(`unknown model variant "${variant}" (dpdfnet.json has: ${Object.keys(info.models ?? {}).join(', ')})`);
    return entry;
}

async function sha256(bytes) {
    // Browsers give crypto.subtle only to secure pages (https or localhost); the microphone needs one too.
    if (!globalThis.crypto?.subtle) throw new Error('dpdfnet-web needs a secure context (https or localhost) to verify the model');
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

/**
 * Check `bytes` against the entry's sha256 and open it. A missing file that a server answers
 * with an HTML page and status 200 fails here, not deep inside the runtime.
 * Resolves to { run, chunk, close } where `chunk` is the samples per model call.
 */
export async function openModel(ort, entry, bytes) {
    if ((await sha256(bytes)) !== entry.sha256) throw new Error(`model file does not match dpdfnet.json (expected ${entry.file})`);
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    async function run(feeds) {
        const tensors = {};
        for (const [name, { data, dims }] of Object.entries(feeds)) tensors[name] = new ort.Tensor('float32', data, dims);
        const out = await session.run(tensors);
        const plain = {};
        for (const [name, t] of Object.entries(out)) plain[name] = t.data;
        return plain;
    }
    // The 8-bit model takes exactly fixedT frames per call; the fp32 one takes any, and 10 (100 ms) is used.
    return { run, chunk: (entry.fixedT ?? 10) * HOP, close: () => session.release() };
}
