// dpdfnet-web/mic: denoise the microphone live.
import type { Denoiser, DenoiserOptions } from './index.js';

export interface MicDenoiserOptions extends Omit<DenoiserOptions, 'onAudio'> {
    /**
     * Cleaned 16 kHz mono audio in 100 ms pieces. Latency: the 100 ms piece being gathered, plus
     * the denoiser's 50 ms delay, plus a few milliseconds of processing.
     */
    onAudio?: (pcm: Float32Array) => void;
    /** The same audio before cleaning, at 16 kHz, as it is pushed. */
    onInput?: (pcm: Float32Array) => void;
    /** A MediaStream to use instead of opening the microphone; stop() leaves it running. */
    stream?: MediaStream;
    /** getUserMedia audio constraints. Default { channelCount: 1, noiseSuppression: false }. */
    audio?: MediaTrackConstraints;
    /** Where micProcessor.js ('dpdfnet-web/mic-processor') is served. Default: next to the module. */
    processorUrl?: string | URL;
}

export interface MicDenoiser {
    denoiser: Denoiser;
    stream: MediaStream;
    context: AudioContext;
    /** Stop the microphone (if the helper opened it), the audio graph and the denoiser. */
    stop(): Promise<void>;
}

/** Open the microphone and denoise it until stop(). Resolves once audio is flowing. */
export function startMicDenoiser(options?: MicDenoiserOptions): Promise<MicDenoiser>;
