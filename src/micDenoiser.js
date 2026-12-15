// Optional helper: denoise the microphone live.
//   microphone -> AudioWorklet (micProcessor.js, 16 kHz pieces) -> denoiser worker -> onAudio
//
//   const mic = await startMicDenoiser({ onAudio: (clean) => send(clean) });
//   ...
//   await mic.stop();
import { createDenoiser } from './createDenoiser.js';

const RATE = 16000;

// A 16 kHz context lets the browser resample the microphone properly. Firefox cannot connect
// a microphone to a context at another rate, so there the context runs at the device rate and
// the worklet downsamples on its own.
function connect(media) {
    const context = new AudioContext({ sampleRate: RATE });
    try {
        return { context, source: context.createMediaStreamSource(media) };
    } catch {
        context.close();
        const native = new AudioContext();
        return { context: native, source: native.createMediaStreamSource(media) };
    }
}

/**
 * Open the microphone (or use `stream`) and denoise it until stop(). Options:
 *   onAudio(pcm)    cleaned 16 kHz Float32Array pieces. Latency: the 100 ms piece being
 *                   gathered, plus the denoiser's 50 ms delay, plus a few ms of processing
 *   onInput(pcm)    the same audio before cleaning, as it is pushed (optional)
 *   stream          a MediaStream to use instead of opening the microphone; stop() leaves it running
 *   audio           getUserMedia audio constraints; default { channelCount: 1, noiseSuppression: false }
 *   processorUrl    where micProcessor.js is served; default: next to this file
 *   anything else is passed to createDenoiser (variant, infoUrl, modelUrl, wasmPaths, ...)
 * Resolves once audio is flowing to { denoiser, stream, context, stop }.
 */
export async function startMicDenoiser({ onAudio, onInput, stream, audio = { channelCount: 1, noiseSuppression: false }, processorUrl, ...options } = {}) {
    const denoiser = createDenoiser({ ...options, onAudio });
    let media = stream;
    let graph = null;
    try {
        media ??= await navigator.mediaDevices.getUserMedia({ audio });
        graph = connect(media);
        await graph.context.audioWorklet.addModule(processorUrl ?? new URL('./micProcessor.js', import.meta.url));
        await denoiser.ready;
    } catch (e) {
        await release();
        throw e;
    }

    const { context, source } = graph;
    const node = new AudioWorkletNode(context, 'dpdfnet-mic', { numberOfInputs: 1, numberOfOutputs: 0, channelCount: 1, channelCountMode: 'explicit' });
    node.port.onmessage = ({ data }) => {
        onInput?.(data);
        denoiser.push(data);
    };
    source.connect(node);
    await context.resume(); // a context made without a user gesture can start suspended

    async function release() {
        if (!stream) media?.getTracks().forEach((t) => t.stop());
        if (graph && graph.context.state !== 'closed') await graph.context.close();
        denoiser.close();
    }

    return {
        denoiser,
        stream: media,
        context,
        /** Stop the microphone (if this helper opened it), the audio graph and the denoiser. */
        async stop() {
            node.port.onmessage = null;
            source.disconnect();
            await release();
        },
    };
}
