// One denoising stream over audio of any length: queues what it is given, feeds the model
// whole chunks one at a time and in order, and hands each cleaned chunk to `onAudio`.
// Used by the worker; the model call (`run`) is injected, as in the core.
import { HOP, createDenoiseState, denoiseChunk } from './dpdfnetCore.js';

/**
 * `info` is dpdfnet.json, `run` the model call (see dpdfnetCore.js), `chunk` the samples per
 * model call. `onAudio(pcm, ms)` gets each cleaned chunk (50 ms behind the input) and the
 * milliseconds it took.
 */
export function createStream(info, run, { chunk = 10 * HOP, onAudio }) {
    if (chunk <= 0 || chunk % HOP) throw new Error(`chunk must be whole 10 ms frames, got ${chunk}`);
    let state = createDenoiseState(info);
    let queue = new Float32Array(0); // input not yet cleaned, from `head` on
    let head = 0;
    let generation = 0; // bumped by reset(), so a chunk cleaned across a reset is dropped
    let work = Promise.resolve();

    async function drain() {
        while (queue.length - head >= chunk) {
            const piece = queue.subarray(head, head + chunk);
            head += chunk;
            const before = generation;
            const t0 = performance.now();
            const pcm = (await denoiseChunk(state, piece, run)).slice();
            if (before === generation) onAudio(pcm, performance.now() - t0);
        }
    }

    return {
        /** Queue `pcm`. Resolves once every whole chunk queued so far is cleaned. */
        push(pcm) {
            const next = new Float32Array(queue.length - head + pcm.length);
            next.set(queue.subarray(head));
            next.set(pcm, queue.length - head);
            queue = next;
            head = 0;
            const done = work.then(drain);
            work = done.catch(() => {}); // one failed chunk must not stall the ones after it
            return done;
        },
        /** Start a new stream: fresh state, queued input dropped, and nothing from before arrives later. */
        reset() {
            generation += 1;
            state = createDenoiseState(info);
            queue = new Float32Array(0);
            head = 0;
        },
    };
}
