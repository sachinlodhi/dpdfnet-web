// dpdfnet-web: the main-thread handle on the denoiser worker.

export type Variant = 'qint8' | 'fp32';

export interface DenoiserOptions {
    /** 'qint8' (3.1 MB, the default) or 'fp32' (8.7 MB). */
    variant?: Variant;
    /** dpdfnet.json. Default: this package's models/dpdfnet.json, located from the module's URL. */
    infoUrl?: string | URL;
    /** The .onnx file. Default: the variant's file next to `infoUrl`. */
    modelUrl?: string | URL;
    /** onnxruntime-web's `env.wasm.wasmPaths`. Default: the runtime finds its .wasm next to itself. */
    wasmPaths?: string | URL | { wasm?: string | URL; mjs?: string | URL };
    /**
     * URL of onnxruntime-web's `dist/ort.wasm.bundle.min.mjs`, for a page with neither a bundler nor
     * an import map entry for 'onnxruntime-web/wasm' (module workers do not see import maps).
     */
    ortUrl?: string | URL;
    /** WebAssembly threads. Default 1; more needs a cross-origin isolated page; for one stream it measured within run-to-run noise (two threads) or slower (four). */
    numThreads?: number;
    /** A worker you built from 'dpdfnet-web/worker', used instead of starting one. */
    worker?: Worker;
    /** Cleaned 16 kHz mono audio, in order, in pieces of `chunk` samples, 50 ms behind the input. */
    onAudio?: (pcm: Float32Array) => void;
    /** Loading or processing failed. */
    onError?: (error: Error) => void;
}

export interface DenoiserReady {
    /** Samples per model call and per `onAudio` piece (1600 = 100 ms). */
    chunk: number;
    /** Milliseconds to load the runtime and the model. */
    loadMs: number;
    /** WebAssembly threads in use. */
    threads: number;
}

export interface DenoiserTiming {
    /** Chunks cleaned so far. */
    chunks: number;
    /** Milliseconds spent cleaning them, in total. */
    totalMs: number;
    /** The slowest chunk, in milliseconds. */
    maxMs: number;
}

export interface Denoiser {
    /** Resolves once the model is loaded; rejects if it cannot load or the handle is closed first. */
    readonly ready: Promise<DenoiserReady>;
    /** Updated as chunks arrive. */
    readonly timing: Readonly<DenoiserTiming>;
    /** Queue 16 kHz mono audio, any length. The array is copied. */
    push(pcm: Float32Array): void;
    /** Start a new stream: fresh state, queued audio dropped, no older output arrives after this. */
    reset(): void;
    /** Stop the worker. */
    close(): void;
}

/** Start a denoiser worker: one stream, 16 kHz mono in and out. */
export function createDenoiser(options?: DenoiserOptions): Denoiser;
