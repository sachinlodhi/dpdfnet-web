// Demo page logic: load the denoiser, clean a file or 8 s of microphone audio, play the
// original and the cleaned audio side by side, and show what it cost. Live mode plays the
// microphone back cleaned as you talk.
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

// Live: hear the microphone cleaned as you talk.
// Each cleaned 100 ms piece is the clock. When one arrives, it (or the original piece it came
// from) is scheduled on the capture context, exactly 0.1 s after the previous one, so playback
// and capture share one clock and cannot drift apart. Both signals are also drawn as levels,
// lined up in time, so the effect shows without listening.
const LEAD = 0.06; // seconds queued ahead of the playhead, to absorb uneven arrival (chunks took up to ~30 ms)
const COL = 160; // samples per column of the picture: 10 ms
const COLS = 600; // columns shown: 6 s
let live = null;

const hearing = () => document.querySelector('input[name="hear"]:checked').value;

function liveControls(running) {
    $('liveListen').hidden = running;
    $('liveWatch').hidden = running;
    $('liveStop').hidden = !running;
    $('liveHear').hidden = !running;
    $('record').disabled = running;
}

// Level of each 10 ms column of `pcm`, 0 (-70 dBFS or less) to 1 (0 dBFS), into a ring.
function levels(pcm, ring, count) {
    const columns = pcm.length / COL;
    for (let c = 0; c < columns; c++) {
        let sum = 0;
        for (let i = c * COL; i < (c + 1) * COL; i++) sum += pcm[i] * pcm[i];
        const db = 10 * Math.log10(sum / COL + 1e-12);
        ring[(count + c) % COLS] = Math.min(1, Math.max(0, (db + 70) / 70));
    }
    return count + columns;
}

function draw(state) {
    const { canvas, ctx, dpr, colors } = state.view;
    const w = canvas.width;
    const lane = canvas.height / 2;
    const cw = w / COLS;
    ctx.clearRect(0, 0, w, canvas.height);
    ctx.fillStyle = colors.line;
    ctx.fillRect(0, lane, w, Math.max(1, dpr));
    const lanes = [
        [state.orig, state.origCount, colors.muted, 'Original'],
        [state.clean, state.cleanCount, colors.accent, 'Cleaned'],
    ];
    lanes.forEach(([ring, count, color, label], n) => {
        const mid = lane * n + lane / 2;
        ctx.fillStyle = color;
        for (let c = Math.max(0, state.origCount - COLS); c < count; c++) {
            const half = Math.max(0.5 * dpr, (lane / 2 - 4 * dpr) * ring[c % COLS]);
            ctx.fillRect(w - (state.origCount - c) * cw, mid - half, Math.max(1, cw), 2 * half);
        }
        ctx.fillStyle = colors.fg;
        ctx.fillText(label, 8 * dpr, lane * n + 16 * dpr);
    });
}

function liveText(state) {
    const parts = [stats(state.mic.denoiser.timing, 0)];
    const hear = hearing();
    parts.push(hear === 'off' ? 'playback off' : `you hear it about ${Math.round(state.lagMs)} ms after you speak, plus the microphone's own buffering`);
    parts.push(`dropouts: ${state.dropouts}`);
    return parts.join(' · ');
}

function onLivePiece(state, piece) {
    // The original piece this cleaned piece came from (originals arrive first).
    const entry = state.queue.shift();
    const original = entry?.pcm ?? new Float32Array(piece.length);

    // The first 50 ms of output come before the input started (the model's delay): leave them out
    // of the picture so the two lanes line up.
    state.cleanCount = levels(state.cleanCount ? piece : piece.subarray(DELAY), state.clean, state.cleanCount);

    if (state.gain) {
        const context = state.mic.context;
        const hear = hearing();
        const pcm = hear === 'original' ? original : piece;
        const now = context.currentTime;
        let when = state.base + state.n * 0.1;
        if (state.base == null || when < now + 0.005) {
            if (state.base != null) state.dropouts += 1;
            state.base = now + LEAD;
            state.n = 0;
            when = state.base;
        }
        const buffer = context.createBuffer(1, pcm.length, RATE);
        buffer.copyToChannel(pcm, 0);
        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(state.gain);
        source.start(when);
        state.n += 1;
        // From speaking the piece's first sample to hearing it: it was captured 100 ms (original)
        // or 150 ms (cleaned: plus the model's 50 ms) before its piece reached this page.
        if (entry?.at != null) {
            const captured = (hear === 'original' ? CHUNK : CHUNK + DELAY) / RATE;
            state.lagMs = (when - entry.at + captured + (context.outputLatency || 0) + (context.baseLatency || 0)) * 1000;
        }
    }
    draw(state);
    if (state.mic && state.origCount % 50 === 0) $('liveStats').textContent = liveText(state);
}

async function startLive(listen) {
    if (live) return;
    document.querySelector(`input[name="hear"][value="${listen ? 'cleaned' : 'off'}"]`).checked = true;
    liveControls(true);
    $('liveStats').textContent = 'Starting…';
    const canvas = $('liveView');
    canvas.hidden = false;
    const dpr = devicePixelRatio || 1;
    canvas.width = Math.round(canvas.clientWidth * dpr);
    canvas.height = Math.round(canvas.clientHeight * dpr);
    const ctx = canvas.getContext('2d');
    ctx.font = `${12 * dpr}px system-ui, sans-serif`;
    const css = getComputedStyle(document.documentElement);
    const color = (name) => css.getPropertyValue(name).trim();
    const state = {
        mic: null,
        gain: null,
        queue: [],
        base: null,
        n: 0,
        dropouts: 0,
        lagMs: 0,
        orig: new Float32Array(COLS),
        clean: new Float32Array(COLS),
        origCount: 0,
        cleanCount: 0,
        view: { canvas, ctx, dpr, colors: { fg: color('--fg'), muted: color('--muted'), line: color('--line'), accent: color('--accent') } },
    };
    live = state;
    const ns = $('browserNs').checked;
    try {
        state.mic = await startMicDenoiser({
            ...options(),
            audio: { channelCount: 1, noiseSuppression: ns, echoCancellation: ns, autoGainControl: ns },
            onInput: (piece) => {
                if (live !== state) return;
                state.queue.push({ pcm: piece, at: state.mic?.context.currentTime });
                if (state.queue.length > 20) state.queue.shift(); // never expected; keeps it bounded
                state.origCount = levels(piece, state.orig, state.origCount);
            },
            onAudio: (piece) => {
                if (live === state) onLivePiece(state, piece);
            },
        });
    } catch (e) {
        if (live === state) {
            live = null;
            liveControls(false);
        }
        showError($('liveStats'), e);
        return;
    }
    if (live !== state) {
        await state.mic.stop(); // Stop was pressed while the microphone was starting
        return;
    }
    const context = state.mic.context;
    state.gain = context.createGain();
    state.gain.gain.value = hearing() === 'off' ? 0 : 1;
    state.gain.connect(context.destination);
    $('liveStats').textContent = 'Listening…';
}

async function stopLive() {
    const state = live;
    if (!state) return;
    live = null;
    liveControls(false);
    if (!state.mic) {
        $('liveStats').textContent = 'Stopped.'; // startLive stops the microphone once it has started
        return;
    }
    const text = state.n ? liveText(state) : '';
    await state.mic.stop();
    $('liveStats').textContent = text ? `Stopped. ${text}` : 'Stopped.';
}

$('liveListen').onclick = () => startLive(true);
$('liveWatch').onclick = () => startLive(false);
$('liveStop').onclick = () => stopLive();
addEventListener('pagehide', () => stopLive());
for (const radio of document.querySelectorAll('input[name="hear"]')) {
    radio.onchange = () => {
        if (!live?.gain) return;
        live.gain.gain.setTargetAtTime(hearing() === 'off' ? 0 : 1, live.mic.context.currentTime, 0.01);
        $('liveStats').textContent = liveText(live);
    };
}

$('record').onclick = async () => {
    $('record').disabled = true;
    $('liveListen').disabled = true;
    $('liveWatch').disabled = true;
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
        $('liveListen').disabled = false;
        $('liveWatch').disabled = false;
    }
};
