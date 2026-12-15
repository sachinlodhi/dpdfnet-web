// dpdfnet-web/node: denoise whole recordings in Node (onnxruntime-web's WebAssembly build).

export interface NodeDenoiseOptions {
    /** 'qint8' (the default) or 'fp32'. */
    variant?: 'qint8' | 'fp32';
    /** dpdfnet.json. Default: this package's models/dpdfnet.json. */
    infoPath?: string;
    /** The .onnx file. Default: the variant's file next to `infoPath`. */
    modelPath?: string;
}

/** Clean 16 kHz mono audio. Resolves to the same length, aligned with the input (the 50 ms delay is removed). */
export function denoiseArray(pcm: Float32Array, options?: NodeDenoiseOptions): Promise<Float32Array>;

/**
 * Clean a 16 kHz WAV file (16, 24 or 32-bit integer, or 32-bit float; channels mixed to mono).
 * `out` writes the result as a 16-bit WAV. Resolves to the cleaned audio. Rejects other sample rates.
 */
export function denoiseFile(path: string, options?: NodeDenoiseOptions & { out?: string }): Promise<Float32Array>;
