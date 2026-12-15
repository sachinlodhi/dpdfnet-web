// dpdfnet-web/core: the signal processing around the model, with the model call passed in.

/** Sample rate in and out: 16000. */
export const RATE: number;
/** Samples per 10 ms frame: 160. Every chunk is a whole number of frames. */
export const HOP: number;
/** How far the output lags the input: 800 samples (50 ms). */
export const DELAY_SAMPLES: number;

/** models/dpdfnet.json, written by scripts/export_model.py (only these fields are read here). */
export interface DenoiseInfo {
    erbFb: ArrayLike<number>;
    erbInit: ArrayLike<number>;
    specInit: ArrayLike<number>;
}

/** One stream's state. Opaque: create it with createDenoiseState and pass it back unchanged. */
export interface DenoiseState {
    readonly __dpdfnetState: unique symbol;
}

/** A model input: data plus its tensor shape. */
export interface Feed {
    data: Float32Array;
    dims: number[];
}

export type Feeds = Record<string, Feed>;
/** The model's outputs by name. */
export type Outputs = Record<string, Float32Array>;
/** Runs the model on `feeds`, for example through onnxruntime-web. */
export type RunModel = (feeds: Feeds) => Promise<Outputs>;

export function createDenoiseState(info: DenoiseInfo): DenoiseState;
/** Turn `pcm` (T * 160 samples) into the model's inputs, advancing the feature state. */
export function prepareStep(state: DenoiseState, pcm: Float32Array): { T: number; feeds: Feeds };
/** Take the model's outputs for a step of T frames, keep its new state, return T * 160 cleaned samples. */
export function finishStep(state: DenoiseState, outputs: Outputs, T: number): Float32Array;
/** prepareStep, run, finishStep. */
export function denoiseChunk(state: DenoiseState, pcm: Float32Array, run: RunModel): Promise<Float32Array>;
