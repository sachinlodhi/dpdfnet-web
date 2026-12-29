// AudioWorklet for micDenoiser.js: turns input at the context's rate into 100 ms pieces
// (1600 samples) at 16 kHz and posts them to the main thread. Each output sample is the mean
// of the input samples it spans: a pass-through at 16 kHz, a crude low-pass above it.
// No imports, so it can be loaded straight from its URL.

const OUT_RATE = 16000;
const PIECE = 1600;

class DpdfnetMicProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        this.step = sampleRate / OUT_RATE; // input samples per output sample
        this.pos = 0; // input samples seen for the current output sample
        this.sum = 0;
        this.count = 0;
        this.out = new Float32Array(PIECE);
        this.filled = 0;
    }

    process(inputs) {
        const input = inputs[0]?.[0];
        if (!input) return true;
        for (let i = 0; i < input.length; i += 1) {
            this.sum += input[i];
            this.count += 1;
            this.pos += 1;
            if (this.pos >= this.step) {
                this.pos -= this.step;
                this.out[this.filled] = this.sum / this.count;
                this.filled += 1;
                this.sum = 0;
                this.count = 0;
                if (this.filled === PIECE) {
                    this.port.postMessage(this.out.slice());
                    this.filled = 0;
                }
            }
        }
        return true;
    }
}

registerProcessor('dpdfnet-mic', DpdfnetMicProcessor);
