// Demo page logic: load the denoiser, clean a file or 8 s of microphone audio, play the
// original and the cleaned audio side by side, and show what it cost.
import { createDenoiser } from '../src/createDenoiser.js';
import { DELAY_SAMPLES as DELAY, RATE } from '../src/dpdfnetCore.js';
import { startMicDenoiser } from '../src/micDenoiser.js';

const CHUNK = 1600; // the worker's 100 ms piece
const $ = (id) => document.getElementById(id);

const options = () => ({ variant: $('variant').value });

function wav(pcm) {
    const buf = new DataView(new ArrayBuffer(44 + pcm.length * 2));
    const str = (at, s) => [...s].forEach((c, i) => buf.setUint8(at + i, c.charCodeAt(0)));
    str(0, 'RIFF'); buf.setUint32(4, 36 + pcm.length * 2, true); str(8, 'WAVE'); str(12, 'fmt ');
    buf.setUint32(16, 16, true); buf.setUint16(20, 1, true); buf.setUint16(22, 1, true);
    buf.setUint32(24, RATE, true); buf.setUint32(28, RATE * 2, true); buf.setUint16(32, 2, true); buf.setUint16(34, 16, true);
    str(36, 'data'); buf.setUint32(40, pcm.length * 2, true);
    pcm.forEach((v, i) => buf.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, v)) * 0x7fff), true));
    return URL.createObjectURL(new Blob([buf], { type: 'audio/wav' }));
}

function stats(timing, audioSeconds, wallMs) {
    const avg = timing.totalMs / Math.max(1, timing.chunks);
    const parts = [
        `${timing.chunks} chunks of 100 ms`,
        `${avg.toFixed(2)} ms each on average (max ${timing.maxMs.toFixed(1)} ms)`,
        `${avg.toFixed(1)}% of one core`,
    ];
    if (wallMs) parts.push(`${(audioSeconds / (wallMs / 1000)).toFixed(1)}x real time end to end`);
    return parts.join(' · ');
}

// Clean `pcm` with a fresh denoiser; resolves to the cleaned audio, trimmed of the 50 ms delay so
// original and cleaned line up.
async function cleanAll(pcm) {
    const padded = new Float32Array(Math.ceil((pcm.length + DELAY) / CHUNK) * CHUNK);
    padded.set(pcm);
    const out = new Float32Array(padded.length);
    let got = 0;
    let done;
    const finished = new Promise((resolve) => { done = resolve; });
    const d = createDenoiser({
        ...options(),
        onAudio: (piece) => {
            out.set(piece, got);
            got += piece.length;
            if (got >= padded.length) done();
        },
    });
    try {
        const { loadMs } = await d.ready;
        const t0 = performance.now();
        d.push(padded);
        await finished;
        return { clean: out.slice(DELAY, DELAY + pcm.length), timing: { ...d.timing }, wallMs: performance.now() - t0, loadMs };
    } finally {
        d.close();
    }
}

// Decoding in a 16 kHz context resamples once (and not at all for a 16 kHz file).
async function decode16k(file) {
    const audio = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await file.arrayBuffer());
    const mono = new Float32Array(audio.length);
    for (let c = 0; c < audio.numberOfChannels; c++) {
        const ch = audio.getChannelData(c);
        for (let i = 0; i < ch.length; i++) mono[i] += ch[i] / audio.numberOfChannels;
    }
    return mono;
}

function showError(el, e) {
    el.innerHTML = '';
    const span = document.createElement('span');
    span.className = 'err';
    span.textContent = e?.message ?? String(e);
    el.append(span);
}

$('variant').onchange = () => {
    $('status').textContent = 'Loads on first use.';
};

// Optional: everything below loads the model itself. This only fetches it ahead of time.
$('load').onclick = async () => {
    $('status').textContent = 'Loading…';
    const d = createDenoiser(options());
    try {
        const { loadMs } = await d.ready;
        $('status').textContent = `Loaded in ${loadMs} ms.`;
    } catch (e) {
        showError($('status'), e);
    } finally {
        d.close();
    }
};

const fileControls = () => [$('file'), ...document.querySelectorAll('.sample')];

async function cleanRecording(blob, name) {
    fileControls().forEach((el) => { el.disabled = true; });
    $('fileStats').textContent = `Cleaning ${name}…`;
    try {
        const pcm = await decode16k(blob);
        const { clean, timing, wallMs, loadMs } = await cleanAll(pcm);
        const seconds = pcm.length / RATE;
        $('fileStats').textContent = `${name}: ${seconds.toFixed(1)} s of audio, model loaded in ${loadMs} ms. ${stats(timing, seconds, wallMs)}`;
        $('fileIn').src = wav(pcm);
        $('fileOut').src = wav(clean);
        $('fileAB').hidden = false;
    } catch (err) {
        showError($('fileStats'), err);
    } finally {
        fileControls().forEach((el) => { el.disabled = false; });
    }
}

$('file').onchange = (e) => {
    const file = e.target.files?.[0];
    if (file) cleanRecording(file, file.name);
};

// Drop a file anywhere on the page.
let dragDepth = 0;
addEventListener('dragenter', (e) => { e.preventDefault(); if (++dragDepth === 1) $('drop').classList.add('over'); });
addEventListener('dragleave', () => { if (--dragDepth === 0) $('drop').classList.remove('over'); });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    $('drop').classList.remove('over');
    const file = e.dataTransfer?.files?.[0];
    if (file && !$('file').disabled) cleanRecording(file, file.name);
});

// The noisy halves of the listening samples (samples/README.md).
for (const button of document.querySelectorAll('.sample')) {
    button.onclick = async () => {
        const name = button.dataset.name;
        try {
            const res = await fetch(new URL(`../samples/${name}-noisy.wav`, import.meta.url));
            if (!res.ok) throw new Error(`could not fetch the ${name} sample (HTTP ${res.status})`);
            await cleanRecording(await res.blob(), `the ${button.textContent} sample`);
        } catch (err) {
            showError($('fileStats'), err);
        }
    };
}

$('record').onclick = async () => {
    $('record').disabled = true;
    const ns = $('browserNs').checked;
    const total = RATE * 8;
    const original = new Float32Array(total);
    const cleaned = new Float32Array(total + DELAY + CHUNK);
    let inAt = 0;
    let outAt = 0;
    let mic = null;
    let finish;
    const finished = new Promise((resolve) => { finish = resolve; });
    try {
        $('micStats').textContent = 'Starting…';
        mic = await startMicDenoiser({
            ...options(),
            audio: { channelCount: 1, noiseSuppression: ns, echoCancellation: ns, autoGainControl: ns },
            onInput: (piece) => {
                original.set(piece.subarray(0, Math.max(0, total - inAt)), inAt);
                inAt += piece.length;
            },
            onAudio: (piece) => {
                cleaned.set(piece.subarray(0, Math.max(0, cleaned.length - outAt)), outAt);
                outAt += piece.length;
                if (mic) $('micStats').textContent = `Recording… ${stats(mic.denoiser.timing, outAt / RATE)}`;
                if (outAt >= total + DELAY) finish();
            },
        });
        await finished;
        const timing = { ...mic.denoiser.timing };
        await mic.stop();
        $('micStats').textContent = `8 s recorded, cleaned live at ${mic.context.sampleRate} Hz capture. ${stats(timing, total / RATE)}`;
        $('micIn').src = wav(original);
        $('micOut').src = wav(cleaned.subarray(DELAY, DELAY + total));
        $('micAB').hidden = false;
    } catch (e) {
        await mic?.stop();
        showError($('micStats'), e);
    } finally {
        $('record').disabled = false;
    }
};
