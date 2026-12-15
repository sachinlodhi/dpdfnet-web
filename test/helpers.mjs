// Shared by the tests: where the git-ignored model and fixture live, and a stand-in model.
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
// Overridable so the skip path can be exercised without moving anything.
export const MODELS = process.env.DPDFNET_MODELS ?? `${root}models`;
export const FIXTURES = process.env.DPDFNET_FIXTURES ?? `${root}fixtures`;
export const haveModels = existsSync(`${MODELS}/dpdfnet.json`) && existsSync(`${FIXTURES}/in.f32`);
export const SKIP = !haveModels && 'needs models/ and fixtures/ (npm run export-model -- --fixture-wav <noisy.wav>)';

export const f32 = (path) => new Float32Array(readFileSync(path).buffer.slice(0));
export const readInfo = () => JSON.parse(readFileSync(`${MODELS}/dpdfnet.json`, 'utf8'));

/** Largest absolute difference, and the SNR of `want` against the difference, in dB. */
export function compare(got, want) {
    let maxDiff = 0;
    let err = 0;
    let sig = 0;
    for (let i = 0; i < want.length; i++) {
        const d = got[i] - want[i];
        maxDiff = Math.max(maxDiff, Math.abs(d));
        err += d * d;
        sig += want[i] * want[i];
    }
    return { maxDiff, snrDb: 10 * Math.log10(sig / Math.max(err, 1e-30)) };
}

/** Deterministic noise in [-amp, amp). */
export function noise(n, seed = 1, amp = 0.5) {
    let s = seed >>> 0;
    return Float32Array.from({ length: n }, () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return (s / 2 ** 32 - 0.5) * 2 * amp;
    });
}

/** A dpdfnet.json stand-in: each of the 161 frequency bins feeds one of the 32 bands. */
const band = (bin) => Math.floor((bin * 32) / 161);
export const fakeInfo = {
    erbFb: Float32Array.from({ length: 161 * 32 }, (_, i) => (band(Math.floor(i / 32)) === i % 32 ? 1 : 0)),
    erbInit: new Float32Array(32).fill(-60),
    specInit: new Float32Array(96).fill(1e-3),
};

// The core scales the spectrum it feeds by 1 / 320 (its FFT size); multiplying it back gives the
// unchanged spectrum.
const UNSCALE = 320;
const INPUTS = new Set(['erb_feat', 'spec_feat', 'spec_scaled']);

/**
 * A stand-in for the model. With `memory` off it returns the input spectrum unchanged and the
 * state as given. With it on, a gain on the output follows everything the stream has seen, through
 * the core's feature state (erb_feat) and the model state (h_enc), so mixed-up state shows.
 * `delayMs` makes each call take that long.
 */
export function fakeModel({ memory = false, delayMs = 0 } = {}) {
    return async (feeds) => {
        if (delayMs) await new Promise((r) => setTimeout(r, delayMs));
        const out = {};
        for (const [name, { data }] of Object.entries(feeds)) if (!INPUTS.has(name)) out[`${name}_out`] = data.slice();
        let gain = 1;
        if (memory) {
            const h = out.h_enc_out;
            const erb = feeds.erb_feat.data;
            h[0] = 0.9 * h[0] + 0.1 * Math.tanh(erb.reduce((a, b) => a + b, 0) / erb.length);
            gain = 1 + h[0];
        }
        out.spec_e = feeds.spec_scaled.data.map((v) => v * UNSCALE * gain);
        return out;
    };
}
