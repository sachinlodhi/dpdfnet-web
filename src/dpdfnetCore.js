// dpdfnet-web core: the signal processing around the DPDFNet speech-denoising model, for one
// stream. A JavaScript port of fast-dpdfnet's streamer.py (github.com/suyash-singh101/fast-dpdfnet
// @ 87b4d58, Apache-2.0, by Suyash Singh); the model and architecture are Ceva's DPDFNet
// (Apache-2.0). Changes from the original: one stream instead of a batch, typed arrays instead
// of numpy, a direct 320-point DFT instead of numpy's FFT, and the model call passed in, so this
// file has no runtime and runs unchanged in browsers, workers and Node.
//
// 16 kHz mono in, 16 kHz mono out, 10 ms frames (160 samples), 50 ms delay.
// Every call takes a whole number of frames; the model state lives in `state`.

export const RATE = 16000;
export const HOP = 160;
/**
 * How far the output lags the input: 50 ms. 10 ms is the STFT and overlap-add (a pass-through
 * model comes out exactly 160 samples late), the other 40 ms inside the model (it emits each
 * frame 4 frames late) (measured: the output best matches the input 800 samples on).
 */
export const DELAY_SAMPLES = 800;
const NFFT = 320;
const BINS = 161;
const ERB = 32;
const DF = 96;
const ALPHA = Math.fround(0.98);
const ONE_MINUS_ALPHA = Math.fround(0.02);
const SPEC_SCALE = Math.fround(0.003125);
const DB = Math.fround(10 / 2.3025851249694824);

// The model's recurrent state, as [name, dims] for one stream.
const MODEL_STATE = [
    ['erb_c0_buf', [1, 1, 2, ERB]],
    ['df_c0_buf', [1, 2, 2, DF]],
    ['h_enc', [1, 1, 256]],
    ['h_erb', [2, 1, 256]],
    ['h_df', [2, 1, 256]],
    ['df_convp_buf', [1, 64, 4, DF]],
    ['mask_spec_buf', [1, 2, BINS, 2]],
    ['coefs_buf', [1, 2, DF, 5, 2]],
    ['df_spec_buf', [1, 4, BINS, 2]],
];

const size = (dims) => dims.reduce((a, b) => a * b, 1);

const WINDOW = Float32Array.from({ length: NFFT }, (_, i) => {
    const s = Math.sin((Math.PI * (i + 0.5)) / NFFT);
    return Math.sin(0.5 * Math.PI * s * s);
});
const COS = Float64Array.from({ length: NFFT }, (_, i) => Math.cos((2 * Math.PI * i) / NFFT));
const SIN = Float64Array.from({ length: NFFT }, (_, i) => Math.sin((2 * Math.PI * i) / NFFT));

// numpy.fft.rfft(x, 320) into re/im (161 bins each).
function rdft(x, re, im) {
    for (let k = 0; k < BINS; k++) {
        let sr = 0;
        let si = 0;
        for (let n = 0, idx = 0; n < NFFT; n++, idx = (idx + k) % NFFT) {
            sr += x[n] * COS[idx];
            si -= x[n] * SIN[idx];
        }
        re[k] = sr;
        im[k] = si;
    }
}

// numpy.fft.irfft(X, 320): the imaginary parts of bins 0 and 160 are ignored.
function irdft(re, im, out) {
    for (let n = 0; n < NFFT; n++) {
        let s = re[0] + (n % 2 ? -re[BINS - 1] : re[BINS - 1]);
        for (let k = 1, idx = n; k < BINS - 1; k++, idx = (idx + n) % NFFT) {
            s += 2 * (re[k] * COS[idx] - im[k] * SIN[idx]);
        }
        out[n] = s / NFFT;
    }
}

/** `info` is models/dpdfnet.json, written by scripts/export_model.py. */
export function createDenoiseState(info) {
    const model = {};
    for (const [name, dims] of MODEL_STATE) model[name] = { data: new Float32Array(size(dims)), dims };
    return {
        erbFb: Float32Array.from(info.erbFb),
        erbSt: Float32Array.from(info.erbInit),
        specSt: Float32Array.from(info.specInit),
        stftTail: new Float32Array(HOP),
        olaTail: new Float32Array(HOP),
        model,
    };
}

/**
 * Turn `pcm` (T * 160 samples) into the model's inputs, advancing the feature state.
 * Returns { T, feeds } with feeds as { name: { data: Float32Array, dims } }.
 */
export function prepareStep(state, pcm) {
    if (pcm.length === 0 || pcm.length % HOP) throw new Error(`need whole 10 ms frames, got ${pcm.length} samples`);
    const T = pcm.length / HOP;
    const buf = new Float32Array(HOP + pcm.length);
    buf.set(state.stftTail);
    buf.set(pcm, HOP);
    state.stftTail = pcm.slice(-HOP);

    const erbFeat = new Float32Array(T * ERB);
    const specFeat = new Float32Array(2 * T * DF);
    const specScaled = new Float32Array(T * BINS * 2);
    const frame = new Float32Array(NFFT);
    const re = new Float64Array(BINS);
    const im = new Float64Array(BINS);
    const pwr = new Float32Array(BINS);
    const { erbFb, erbSt, specSt } = state;

    for (let t = 0; t < T; t++) {
        for (let n = 0; n < NFFT; n++) frame[n] = buf[t * HOP + n] * WINDOW[n];
        rdft(frame, re, im);
        for (let f = 0; f < BINS; f++) {
            const r = Math.fround(Math.fround(re[f]) * SPEC_SCALE);
            const i = Math.fround(Math.fround(im[f]) * SPEC_SCALE);
            specScaled[(t * BINS + f) * 2] = r;
            specScaled[(t * BINS + f) * 2 + 1] = i;
            pwr[f] = r * r + i * i;
        }
        for (let e = 0; e < ERB; e++) {
            let acc = 0;
            for (let f = 0; f < BINS; f++) acc += pwr[f] * erbFb[f * ERB + e];
            const raw = Math.fround(Math.log(Math.fround(acc) + 1e-10) * DB);
            erbSt[e] = erbSt[e] * ALPHA + raw * ONE_MINUS_ALPHA;
            erbFeat[t * ERB + e] = (raw - erbSt[e]) * 0.025;
        }
        for (let f = 0; f < DF; f++) {
            specSt[f] = specSt[f] * ALPHA + Math.sqrt(pwr[f]) * ONE_MINUS_ALPHA;
            const div = 1 / Math.sqrt(specSt[f] + 1e-12);
            specFeat[t * DF + f] = specScaled[(t * BINS + f) * 2] * div; // channel 0: real
            specFeat[(T + t) * DF + f] = specScaled[(t * BINS + f) * 2 + 1] * div; // channel 1: imaginary
        }
    }

    const feeds = {
        erb_feat: { data: erbFeat, dims: [1, 1, T, ERB] },
        spec_feat: { data: specFeat, dims: [1, 2, T, DF] },
        spec_scaled: { data: specScaled, dims: [1, T, BINS, 2] },
    };
    for (const [name] of MODEL_STATE) feeds[name] = state.model[name];
    return { T, feeds };
}

/**
 * Take the model's outputs ({ name: Float32Array }) for a step of T frames, keep its new
 * state, and return the denoised T * 160 samples.
 */
export function finishStep(state, outputs, T) {
    for (const [name] of MODEL_STATE) state.model[name].data = outputs[`${name}_out`];
    const spec = outputs.spec_e; // [1, T, 161, 2]
    const out = new Float32Array((T + 1) * HOP);
    out.set(state.olaTail);
    const re = new Float64Array(BINS);
    const im = new Float64Array(BINS);
    const td = new Float64Array(NFFT);
    for (let t = 0; t < T; t++) {
        for (let f = 0; f < BINS; f++) {
            re[f] = spec[(t * BINS + f) * 2];
            im[f] = spec[(t * BINS + f) * 2 + 1];
        }
        irdft(re, im, td);
        for (let n = 0; n < NFFT; n++) out[t * HOP + n] += Math.fround(td[n]) * WINDOW[n];
    }
    state.olaTail = out.slice(T * HOP);
    return out.subarray(0, T * HOP);
}

/** Denoise one chunk. `run(feeds)` calls the model and resolves to { name: Float32Array }. */
export async function denoiseChunk(state, pcm, run) {
    const { T, feeds } = prepareStep(state, pcm);
    return finishStep(state, await run(feeds), T);
}
