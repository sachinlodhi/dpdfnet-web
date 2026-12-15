# Results: output quality and speech recognition

Measured 2026-12-14 on an x86-64 Linux machine. Every system ran on CPU, one thread per process.

**Systems compared**
- **JS fp32 / JS qint8:** `src/dpdfnetCore.js` with onnxruntime-web 1.31.1 (WebAssembly, 1 thread) in Node 22. Each file is one fresh stream fed in 100 ms chunks.
- **Python fp32 / Python qint8:** fast-dpdfnet @ 87b4d58, `FastDPDFNet.enhance()`, onnxruntime 1.23.2.
- **Ceva's published output:** Ceva's own published DPDFNet-baseline outputs from the evaluation set.

**Data** ([DATA.md](DATA.md)):
- 81 long clips from Ceva's DPDFNet evaluation set: Spanish, French and German, 9 noise scenes, SNR 0/5/10 dB.
- The 824-utterance VoiceBank+DEMAND test set.
- The same 824 utterances re-mixed at 0/5/10 dB with their own noise.

Commands are in [README.md](README.md). Raw per-file numbers are in `results/*.json`. Every table is regenerated into `results/tables.md` by `report.py`.

## Summary

**Is the JS port's output the same as the Python original's?** Yes.
- **fp32:** given the same input framing, the JS port matches Python to within 6.9e-6 on the worst of 3,377 files, at ≥ 110 dB SNR (median 134 dB).
- **qint8:** the 8-bit model is ≥ 49 dB from Python's 8-bit model (median 68 dB). The two runtimes' int8 kernels differ. The 8-bit model is itself only about 53 dB from fp32.
- **Mean quality:** on every metric, data set and SNR band, the means of Python fp32, JS fp32 and JS qint8 agree to within 0.02 PESQ, 0.001 STOI/ESTOI and 0.011 dB SI-SNR by SNR band (by noise scene: 0.027 PESQ and 0.063 dB SI-SNR).
- **Anchor:** the output also matches Ceva's own published output of the same model (27 Spanish clips): PESQ 3.17 against 3.16, with identical STOI, ESTOI and SI-SNR.

**Does denoising help speech recognition?** Mostly no. It helps a small offline recogniser only in heavy noise, and it does not help Whisper, which leans worse.
- **Vosk small (Kaldi, the kind of model a browser runs):**
  - **0 dB:** denoising cuts WER from 20.8 % to 18.5 % (−2.3 points, 95% CI [−3.4, −1.1]). It does the same at 2.5 dB.
  - **5–7.5 dB:** no measurable effect.
  - **Higher SNRs:** it adds 1–2 points in the two bands where the change is significant: +1.0 [+0.3, +1.6] on the 10 dB re-mix and +2.1 [+0.9, +3.6] at 17.5 dB. At 12.5 dB the change, +0.3 [−0.8, +1.5], is not significant.
  - **Averaged over all SNRs:** zero.
  - **Where the loss falls:** at 17.5 dB, the loss sits mostly on the first two words of each utterance: +4.7 points there [+2.5, +7.4], against +1.2 for the rest.
  - **Not a cold start:** a 2 s noise-only pre-roll into the denoiser does not remove the loss.
  - **Loud onsets are not turned down** (−0.05 dB), but the quiet material just before them is removed (−16 dB). Weak first consonants may sit there; whether that costs the first words is untested.
- **Whisper small:** no statistically significant benefit in any band, and it leans worse.
  - **English (210-file stratified subset):**
    - WER goes 4.8 % → 6.1 % on VoiceBank+DEMAND (+1.4 [−0.6, +3.5]) and 4.5 % → 5.9 % on the re-mix (+1.3 [−1.3, +3.5]). Both intervals include zero.
    - Denoising made 9 of 120 and 11 of 90 files worse, and only 4 and 2 better.
    - About 200 words per band, so one word is about 0.5 points.
  - **Long multilingual clips (27 clips, pseudo-reference):**
    - Without VAD, denoised audio set off more repetition loops (5 clips, against 2 for noisy).
    - With faster-whisper's VAD filter, denoising was worse on 19 of 27 clips and better on 6. The pooled WER difference is −1.0 [−12.0, +5.8], because one noisy clip still loops.
    - With that clip excluded (chosen after seeing the results), the difference is +4.1 [+1.9, +6.7].
- **qint8 vs fp32:** qint8 behaves like fp32 for recognition (within 0.4 points on Vosk).

PESQ, STOI and SI-SNR improve a lot, so this agrees with fast-dpdfnet issue #5: perceptual-quality gains do not carry over to ASR. If the output feeds a recogniser:
- send it the **noisy** audio when the recogniser is Whisper-class;
- use the denoiser for a small Kaldi-class model only when the input is known to be very noisy (≤ ~2.5 dB).

**One thing to fix: the delay is 50 ms, not 20 ms.**
- **Where it comes from:** 160 samples (10 ms) of STFT and overlap-add plus 640 samples (40 ms) inside the model (split derived in REPORT.md from the pass-through test).
- **The shipped trim:** fast-dpdfnet's `enhance()` drops only 320 samples, so its output is 480 samples (30 ms) late.
- **What that costs:** scored as-is, STOI drops from 0.91 to 0.46 and SI-SNR from +13 dB to −39 dB on the long clips. PESQ realigns internally and does not show it.
- **Ceva's own published outputs** are aligned correctly (lag 0).
- **This report:** every system is scored after removing 800 samples in total.

## Delay and alignment

Cross-correlation against the clean reference covered every file (±2000 samples):

| output | lag after dropping 320 samples | files at that lag | lag after dropping 800 |
|---|---|---|---|
| Python `enhance()` fp32 and qint8 | **480** | 100% of 3,377 | 0 (100%) |
| JS stream fp32 and qint8 (`denoiseChunk`, 100 ms chunks) | **480** | 100% of 3,377 | 0 (100%) |
| Ceva's published output (27 clips) | 0 | 100% | n/a |

Two further checks:
- A clean signal fed through Python `enhance()` correlates at 0.99–1.0 with itself 480 samples later (4 clips).
- Ceva's published output correlates at 1.0 with ours shifted by exactly 480.

**Scoring rule.** All quality numbers below remove 800 samples in total from the streaming input. Python `enhance()` returns 480 samples too few after that, so its tail is zero-filled. Ceva's files are scored as published. The per-file lag before and after the shift is recorded in `results/quality_*.json`.

**What scoring `enhance()` output as-is costs.** Here is JS fp32 scored with only the 320-sample trim:

| metric | Ceva subset, 320 trim | Ceva subset, aligned | VoiceBank+DEMAND, 320 trim | VoiceBank+DEMAND, aligned |
|---|---|---|---|---|
| PESQ-WB | 3.05 | 3.06 | 2.54 | 2.55 |
| STOI | 0.464 | 0.912 | 0.486 | 0.917 |
| ESTOI | 0.395 | 0.824 | 0.317 | 0.828 |
| SI-SNR (dB) | −39.40 | 13.34 | −27.64 | 18.73 |

For live streaming, the audio arrives 50 ms after it was spoken, not 20 ms. Anything that lines the denoised audio up with another signal should use 800 samples: echo references, video, word timestamps.

## JS vs Python agreement, per file

| comparison (3,377 files) | worst max abs diff | worst SNR (dB) | median SNR (dB) |
|---|---|---|---|
| JS fp32 vs Python fp32, same streaming protocol | 6.88e-06 | 110.4 | 134.5 |
| JS qint8 vs Python qint8, same streaming protocol | 5.71e-03 | 49.1 | 67.6 |
| JS fp32 stream vs Python fp32 `enhance()` | 7.09e-02 | 25.8 | 57.8 |
| the same, ignoring the first second | 1.18e-02 | 33.1 | 60.3 |
| Python qint8 vs Python fp32 (the cost of 8 bits) | 5.57e-02 | 28.1 | 53.2 |

**The same streaming protocol** means: the same input samples, a fresh stream, 100 ms chunks through fast-dpdfnet's `process_chunk`, silence padded at the end, and the same trim. Under that protocol, any difference is the port alone.

**Against `enhance()`**, the remaining gap is a protocol difference:
- `enhance()` reflect-pads the start and seeds the STFT with it, while a stream starts from zeros.
- The recurrent state carries that difference for a few seconds, so it matters most on 2–3 s utterances.
- For one such file (`p232_294_snr10`), STOI is 0.938 vs 0.962.

**Per-file PESQ is jumpy, so compare means.** For example, `p257_251_snr10` scores PESQ 2.61 (JS) vs 1.68 (Python `enhance()`), although its STOI (0.950 vs 0.951) and SI-SNR (17.3 vs 17.3 dB) agree. The means agree to within 0.014.

## Quality

### DPDFNet evaluation set: Spanish + French + German, 81 long clips (112–139 s)

PESQ was computed on each whole clip. The clips include speech-free stretches.

| SNR | files | metric | Noisy | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|---|
| all | 81 | PESQ-WB | 1.31 | 3.06 | 3.06 | 3.04 | 3.04 |
| 0 dB | 27 | PESQ-WB | 1.19 | 2.58 | 2.58 | 2.56 | 2.56 |
| 5 dB | 27 | PESQ-WB | 1.28 | 3.11 | 3.11 | 3.10 | 3.10 |
| 10 dB | 27 | PESQ-WB | 1.46 | 3.47 | 3.47 | 3.46 | 3.46 |
| all | 81 | STOI | 0.828 | 0.912 | 0.912 | 0.912 | 0.912 |
| 0 dB | 27 | STOI | 0.737 | 0.857 | 0.857 | 0.857 | 0.857 |
| 5 dB | 27 | STOI | 0.841 | 0.924 | 0.924 | 0.924 | 0.924 |
| 10 dB | 27 | STOI | 0.906 | 0.956 | 0.956 | 0.956 | 0.956 |
| all | 81 | ESTOI | 0.645 | 0.824 | 0.824 | 0.823 | 0.823 |
| 0 dB | 27 | ESTOI | 0.505 | 0.730 | 0.730 | 0.729 | 0.729 |
| 5 dB | 27 | ESTOI | 0.653 | 0.840 | 0.840 | 0.840 | 0.840 |
| 10 dB | 27 | ESTOI | 0.777 | 0.901 | 0.901 | 0.901 | 0.901 |
| all | 81 | SI-SNR (dB) | 0.33 | 13.34 | 13.34 | 13.34 | 13.34 |
| 0 dB | 27 | SI-SNR (dB) | −4.66 | 9.22 | 9.22 | 9.22 | 9.22 |
| 5 dB | 27 | SI-SNR (dB) | 0.26 | 13.51 | 13.51 | 13.51 | 13.51 |
| 10 dB | 27 | SI-SNR (dB) | 5.39 | 17.31 | 17.31 | 17.30 | 17.30 |

The noisy SI-SNR sits below the SNR label because the labels are Ceva's own definition and the clips contain pauses.

Against Ceva's own published output of the same model (the 27 Spanish clips):

| | PESQ-WB | STOI | ESTOI | SI-SNR (dB) |
|---|---|---|---|---|
| Noisy | 1.36 | 0.845 | 0.669 | 0.28 |
| Python fp32 | 3.17 | 0.926 | 0.842 | 13.30 |
| JS fp32 | 3.17 | 0.926 | 0.842 | 13.30 |
| JS qint8 | 3.15 | 0.926 | 0.842 | 13.30 |
| Ceva's published output | 3.16 | 0.926 | 0.842 | 13.30 |

Sample by sample, the aligned JS fp32 output is 53–65 dB SNR from Ceva's published files (median 60 dB) across these 27 clips. That is close but not bit-identical: Ceva's files are 16-bit PCM, and they come from a different export and runtime.

By noise scene, all SNRs pooled. Each cell reads noisy / Python fp32 / JS fp32 / JS qint8:

| noise | PESQ-WB | STOI | SI-SNR (dB) |
|---|---|---|---|
| airport | 1.27 / 2.88 / 2.88 / 2.87 | 0.789 / 0.883 / 0.883 / 0.883 | 0.4 / 12.4 / 12.4 / 12.4 |
| car | 1.35 / 3.44 / 3.44 / 3.43 | 0.890 / 0.951 / 0.951 / 0.951 | 0.2 / 14.6 / 14.6 / 14.6 |
| office | 1.28 / 2.79 / 2.79 / 2.79 | 0.821 / 0.909 / 0.909 / 0.909 | 0.5 / 12.4 / 12.4 / 12.5 |
| pub | 1.26 / 2.83 / 2.83 / 2.82 | 0.779 / 0.885 / 0.885 / 0.885 | 0.4 / 12.7 / 12.7 / 12.7 |
| rain | 1.31 / 3.12 / 3.13 / 3.10 | 0.832 / 0.923 / 0.923 / 0.923 | 0.5 / 13.4 / 13.4 / 13.4 |
| restaurant | 1.24 / 2.71 / 2.71 / 2.69 | 0.780 / 0.878 / 0.878 / 0.878 | 0.5 / 12.2 / 12.2 / 12.2 |
| street | 1.21 / 2.98 / 2.98 / 2.95 | 0.769 / 0.880 / 0.880 / 0.880 | 0.1 / 12.8 / 12.8 / 12.8 |
| subway | 1.42 / 3.14 / 3.14 / 3.11 | 0.859 / 0.932 / 0.932 / 0.932 | 0.2 / 13.6 / 13.6 / 13.5 |
| train | 1.43 / 3.61 / 3.61 / 3.61 | 0.930 / 0.970 / 0.970 / 0.970 | 0.2 / 16.0 / 16.0 / 16.0 |

Babble-like scenes are hardest (restaurant, office, pub, airport). Stationary vehicle noise is easiest (train, car).

### VoiceBank+DEMAND test set: 824 English utterances (2–3 s), native SNR labels

The noisy-input scores (PESQ-WB 1.97, STOI 0.921) match the figures commonly quoted for this test set (PESQ 1.97, STOI ≈ 0.92). That is a sanity check on the scoring.

| SNR | files | metric | Noisy | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|---|
| all | 824 | PESQ-WB | 1.97 | 2.54 | 2.55 | 2.56 | 2.55 |
| 2.5 dB | 207 | PESQ-WB | 1.42 | 2.23 | 2.23 | 2.23 | 2.23 |
| 7.5 dB | 206 | PESQ-WB | 1.76 | 2.54 | 2.54 | 2.54 | 2.54 |
| 12.5 dB | 207 | PESQ-WB | 2.10 | 2.59 | 2.60 | 2.60 | 2.59 |
| 17.5 dB | 204 | PESQ-WB | 2.60 | 2.83 | 2.85 | 2.85 | 2.83 |
| all | 824 | STOI | 0.921 | 0.917 | 0.917 | 0.917 | 0.917 |
| 2.5 dB | 207 | STOI | 0.868 | 0.892 | 0.892 | 0.893 | 0.893 |
| 7.5 dB | 206 | STOI | 0.919 | 0.919 | 0.919 | 0.920 | 0.920 |
| 12.5 dB | 207 | STOI | 0.940 | 0.922 | 0.921 | 0.922 | 0.922 |
| 17.5 dB | 204 | STOI | 0.957 | 0.936 | 0.935 | 0.935 | 0.936 |
| all | 824 | ESTOI | 0.787 | 0.828 | 0.828 | 0.828 | 0.828 |
| 2.5 dB | 207 | ESTOI | 0.670 | 0.779 | 0.780 | 0.779 | 0.779 |
| 17.5 dB | 204 | ESTOI | 0.880 | 0.863 | 0.863 | 0.863 | 0.863 |
| all | 824 | SI-SNR (dB) | 8.45 | 18.73 | 18.73 | 18.72 | 18.72 |
| 2.5 dB | 207 | SI-SNR (dB) | 0.96 | 16.02 | 16.03 | 16.02 | 16.02 |
| 17.5 dB | 204 | SI-SNR (dB) | 15.98 | 20.77 | 20.77 | 20.76 | 20.76 |

On VoiceBank+DEMAND, STOI is unchanged at 7.5 dB and goes **down** at 12.5 and 17.5 dB; ESTOI goes up at 12.5 dB (0.827 → 0.837) and down only at 17.5 dB. On the long clips at 10 dB they go up (0.906 → 0.956). Two explanations look likely:
- **Cold start:** each utterance is processed from a fresh state.
- **Damage to clean-ish speech** on these speakers.

The warm-start test below shows the cold start is not the cause: warm STOI is the same (0.917). So the denoiser itself costs a little intelligibility on speech that is already clean. This test does not establish whether the model saw VoiceBank+DEMAND in training.

### English re-mixed at 0 / 5 / 10 dB: 2,472 files (824 utterances × 3)

| SNR | metric | Noisy | Python fp32 | JS fp32 | JS qint8 |
|---|---|---|---|---|---|
| 0 dB | PESQ-WB | 1.37 | 2.19 | 2.19 | 2.20 |
| 5 dB | PESQ-WB | 1.66 | 2.42 | 2.43 | 2.43 |
| 10 dB | PESQ-WB | 2.04 | 2.62 | 2.63 | 2.63 |
| 0 dB | STOI | 0.865 | 0.892 | 0.891 | 0.892 |
| 5 dB | STOI | 0.907 | 0.912 | 0.911 | 0.912 |
| 10 dB | STOI | 0.936 | 0.924 | 0.924 | 0.924 |
| 0 dB | SI-SNR (dB) | 0.00 | 15.75 | 15.75 | 15.75 |
| 5 dB | SI-SNR (dB) | 5.00 | 17.86 | 17.86 | 17.86 |
| 10 dB | SI-SNR (dB) | 10.00 | 19.46 | 19.45 | 19.45 |

## Speech recognition

**How it was scored**
- WER is computed with `jiwer` and pooled over the files in a row.
- **Text normalisation:** lowercase; Whisper's British→American spelling map; numbers spelled out (`num2words`); punctuation removed. Other languages are casefolded with punctuation removed.
- **Δ** = denoised WER − noisy WER, in points. Negative means denoising helped. The 95% interval is a paired bootstrap over files.
- **"files better / worse"** counts the files where JS fp32 made fewer / more errors than noisy.
- **Clean** is the floor: the same recogniser on the clean recording.

**Recogniser settings**
- **Vosk:** `vosk-model-small-en-us-0.15`, free dictation, no grammar.
- **Whisper:** faster-whisper small, int8, language fixed, beam 5, temperature 0, no conditioning on previous text, no VAD unless stated.

### Vosk small en-US: VoiceBank+DEMAND, all 824 utterances, true transcripts

| SNR | files | clean | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|---|
| all | 824 | 9.1 | 12.8 | 13.0 | 13.2 | +0.2 [−0.5, +1.0] | 11% / 14% |
| 2.5 dB | 207 | 9.6 | 20.6 | 18.1 | 18.4 | **−2.5 [−4.7, −0.5]** | 23% / 18% |
| 7.5 dB | 206 | 9.4 | 11.7 | 12.8 | 13.0 | +1.0 [−0.2, +2.3] | 10% / 16% |
| 12.5 dB | 207 | 7.4 | 8.7 | 9.1 | 9.2 | +0.3 [−0.8, +1.5] | 8% / 10% |
| 17.5 dB | 204 | 10.2 | 9.8 | 12.0 | 12.2 | **+2.1 [+0.9, +3.6]** | 4% / 14% |

### Vosk small en-US: re-mixed at 0/5/10 dB, all 2,472 files, true transcripts

| SNR | files | clean | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|---|
| all | 2472 | 9.2 | 14.7 | 14.5 | 14.5 | −0.2 [−0.7, +0.3] | 15% / 16% |
| 0 dB | 824 | 9.1 | 20.8 | 18.5 | 18.5 | **−2.3 [−3.4, −1.1]** | 22% / 17% |
| 5 dB | 824 | 9.2 | 12.9 | 13.6 | 13.5 | +0.7 [−0.1, +1.6] | 12% / 16% |
| 10 dB | 824 | 9.2 | 10.4 | 11.4 | 11.5 | **+1.0 [+0.3, +1.6]** | 9% / 14% |

Scored against Vosk's own transcript of the clean audio instead (a pseudo-reference), the picture is the same: −2.4 [−3.5, −1.4] at 0 dB and +0.5 [−0.2, +1.3] at 10 dB. All pseudo-reference tables are in `results/tables.md`.

### Whisper small: English, stratified subset, true transcripts

The subset is 30 utterances per SNR band: 120 VoiceBank+DEMAND files, plus 30 utterances × 3 SNRs of the re-mix. Short clips cost about 5 s each on one core (each is padded to Whisper's 30 s window), so the full set was out of budget.

Each band has about 200 reference words, so one word is about 0.5 WER points.

File counts with JS fp32 better / worse than noisy:
- VoiceBank+DEMAND: 4 / 9 of 120.
- Re-mix: 2 / 11 of 90.

| set | SNR | files | clean | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|---|---|
| VoiceBank+DEMAND | all | 120 | 3.4 | 4.8 | 6.1 | 6.3 | +1.4 [−0.6, +3.5] | 3% / 8% |
| | 2.5 dB | 30 | 4.4 | 8.9 | 10.7 | 11.1 | +1.8 [−2.4, +9.0] | 7% / 7% |
| | 7.5 dB | 30 | 3.7 | 5.0 | 6.6 | 6.6 | +1.7 [−3.3, +6.3] | 3% / 13% |
| | 12.5 dB | 30 | 4.3 | 4.3 | 5.8 | 5.8 | +1.4 [+0.0, +4.0] | 0% / 7% |
| | 17.5 dB | 30 | 1.0 | 0.5 | 1.0 | 1.0 | +0.5 [−1.2, +3.0] | 3% / 3% |
| re-mix | all | 90 | 2.5 | 4.5 | 5.9 | 6.2 | +1.3 [−1.3, +3.5] | 2% / 12% |
| | 0 dB | 30 | 2.5 | 7.5 | 9.5 | 10.6 | +2.0 [−4.7, +8.4] | 3% / 20% |
| | 5 dB | 30 | 2.5 | 2.5 | 4.5 | 4.5 | **+2.0 [+0.5, +4.1]** | 0% / 13% |
| | 10 dB | 30 | 2.5 | 3.5 | 3.5 | 3.5 | +0.0 [−1.5, +1.4] | 3% / 3% |

### Whisper small: long multilingual clips, pseudo-reference

The set is 27 Ceva clips, one per SNR × noise scene, with the language drawn at random (11 German, 10 French, 6 Spanish). There are no transcripts, so the reference is Whisper's own transcript of the clean recording.

| decoding | SNR | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse | CER noisy → fp32 |
|---|---|---|---|---|---|---|---|
| no VAD | all (27) | 41.0 | 60.3 | 50.1 | +19.3 [+5.1, +36.4] | 30% / 63% | 25.6 → 35.4 |
| | 0 dB | 67.9 | 113.6 | 94.2 | +45.7 [+4.6, +92.7] | 11% / 78% | 39.5 → 66.7 |
| | 5 dB | 43.5 | 59.6 | 48.0 | +16.1 [+1.3, +32.1] | 22% / 78% | 29.8 → 33.7 |
| | 10 dB | 15.5 | 15.4 | 14.2 | −0.1 [−6.1, +5.8] | 56% / 33% | 9.4 → 9.4 |
| VAD filter | all (27) | 29.0 | 27.9 | 27.7 | −1.0 [−12.0, +5.8] | 22% / 70% | 17.8 → 15.0 |
| | 0 dB | 37.2 | 43.2 | 42.7 | +6.0 [+1.2, +10.5] | 22% / 67% | 20.6 → 23.2 |
| | 5 dB | 38.4 | 25.2 | 24.7 | −13.2 [−40.9, +3.2] | 33% / 56% | 27.2 → 13.3 |
| | 10 dB | 12.8 | 17.4 | 17.5 | +4.6 [+1.4, +9.2] | 11% / 89% | 6.4 → 9.4 |

**Without VAD, the big numbers are repetition loops:** Whisper repeats one phrase dozens of times. Counting files where a 4-word phrase appears ≥ 5 times:
- Loops: clean 0, noisy 2, JS fp32 5, JS qint8 5.
- Without the 7 clips that loop in any condition, WER goes 20.3 → 22.8 (+2.4 [−1.9, +6.3]).

**With the VAD filter, loops nearly vanish** (noisy 1, denoised 0):
- Denoised audio is worse on 19 of the 27 clips and better on 6.
- The pooled difference, −1.0 [−12.0, +5.8], is pulled down by the one noisy clip at 5 dB that still loops.
- Excluding that clip gives 22.5 → 26.6, +4.1 [+1.9, +6.7]. That clip was chosen after seeing the results, so read this as indicative.

### Is the Vosk loss a cold-start effect, or quieter onsets?

Every file above starts the denoiser from a fresh state. `warm_start.py` re-ran JS fp32 on all 824 VoiceBank+DEMAND utterances, first feeding in 2 s of that file's own noise (`noisy − clean`, looped) and then dropping that part of the output. This is a **noise-only pre-roll**. It says nothing about a stream that is already carrying speech. The pre-roll also loops the noise, which joins straight onto the utterance, so small differences between warm and cold are not interpretable.

The script also split Vosk's errors into the first two reference words of each utterance and the rest:

| SNR | Vosk WER: noisy / cold / warm | warm − cold [95% CI] | error rate, first 2 words: noisy / cold / warm | cold − noisy [95% CI] | error rate, rest: noisy / cold / warm | cold − noisy [95% CI] |
|---|---|---|---|---|---|---|
| all | 12.8 / 13.0 / 13.5 | +0.5 [+0.2, +0.8] | 14.4 / 16.0 / 17.5 | +1.6 [−0.1, +3.3] | 12.2 / 11.9 / 12.1 | −0.2 [−1.1, +0.6] |
| 2.5 dB | 20.6 / 18.1 / 18.2 | +0.1 [−0.7, +1.0] | 22.2 / 21.3 / 23.2 | −1.0 [−5.8, +3.6] | 20.1 / 17.0 / 16.4 | **−3.0 [−5.5, −0.8]** |
| 7.5 dB | 11.7 / 12.8 / 13.1 | +0.4 [−0.2, +1.0] | 13.6 / 14.8 / 16.0 | +1.2 [−1.5, +4.1] | 11.1 / 12.0 / 12.1 | +0.9 [−0.6, +2.6] |
| 12.5 dB | 8.7 / 9.1 / 9.8 | +0.7 [+0.2, +1.3] | 9.7 / 11.1 / 12.8 | +1.4 [−1.7, +4.3] | 8.4 / 8.3 / 8.7 | −0.1 [−1.3, +1.1] |
| 17.5 dB | 9.8 / 12.0 / 12.8 | +0.8 [+0.3, +1.5] | 12.3 / 16.9 / 18.1 | **+4.7 [+2.5, +7.4]** | 9.0 / 10.2 / 10.9 | +1.2 [+0.0, +2.7] |

PESQ / STOI for noisy / cold / warm: 1.97 / 2.55 / 2.49 and 0.921 / 0.917 / 0.917.

`onset_level.py` then measured the output/clean level (median over files, dB) at three points in each utterance:
- a **lead-in**: the quiet stretch before speech, 20–30 dB below the utterance's peak (median 480 ms; breaths, room tone, weak first consonants);
- the **first 150 ms** of speech, within 20 dB of the peak;
- **later** speech.

| SNR | lead-in: noisy / cold / warm | first 150 ms of speech | later speech |
|---|---|---|---|
| all | +10.8 / −15.6 / −18.2 | +0.24 / −0.05 / −0.07 | +0.32 / −0.08 / −0.08 |
| 2.5 dB | +18.7 / −17.2 / −20.3 | +1.02 / −0.06 / −0.07 | +1.62 / −0.09 / −0.10 |
| 17.5 dB | +5.0 / −14.2 / −17.3 | +0.04 / −0.07 / −0.07 | +0.06 / −0.08 / −0.08 |

What these two tables show:
- **Where the gains and losses fall.**
  - At 2.5 dB, denoising helps Vosk on the body of the utterance (−3.0 points).
  - At 17.5 dB, it hurts mostly on the first two words (+4.7 points; +1.2 on the rest).
  - Pooled over all SNRs, the first-two-words effect (+1.6) is not significant.
- **Not a cold start.** The noise pre-roll does not remove the loss.
- **Loud onsets keep their level.** Measured from the first frame within 20 dB of the peak, the first 150 ms are at −0.05 dB, like later speech (−0.08 dB).
  - The 20 dB threshold was chosen after a first try at 30 dB.
  - At 30 dB, the "onset" window starts inside the quiet lead-in and comes out about 43 dB down.
- **The weak material before onsets is removed.** The lead-in sits 20–30 dB below the peak in the clean recording, and the output takes it about 16 dB lower still. It may hold weak first consonants as well as breaths and room tone, and so it fits a first-word loss.
- **The cause is untested.** Whether removing that material is what costs Vosk the first words was not measured.

### Level

The output/input RMS of JS fp32, mean over files, in dB:

| set | SNR | whole file | speech frames | denoised vs clean, speech frames |
|---|---|---|---|---|
| Ceva clips | 0 dB | −6.5 | −2.9 | −0.6 |
| | 5 dB | −3.1 | −1.1 | −0.2 |
| | 10 dB | −1.2 | −0.4 | −0.1 |
| VoiceBank+DEMAND | 2.5 dB | −2.7 | −2.5 | −0.1 |
| | 17.5 dB | −0.2 | −0.2 | −0.1 |
| re-mix | 0 dB | −3.2 | −3.0 | −0.1 |

The level drop is the removed noise. The speech itself stays within 0.1–0.6 dB of the clean recording, and the clean recording at that level gives the best WER of all. So loudness cannot explain the ASR losses. Nothing here suggests a gain stage is needed after the denoiser.

## Caveats

**About the data**
- **Synthetic mixtures.** Every noisy file is clean speech plus recorded noise added digitally. There is no reverberation, no Lombard effect and no real microphone.
- **SNR definitions differ between sets.** Ceva's labels are its own; VoiceBank+DEMAND's labels are about 1.5 dB above the plain energy ratio; the re-mix uses the plain energy ratio. So "0 dB re-mix" ≈ "1.5 dB" in VoiceBank's terms.
- **Small speaker sample.** VoiceBank+DEMAND has only 2 speakers.
- **Bootstrap intervals understate uncertainty.** They resample files, not speakers. In the re-mix "all" row, each utterance appears three times.

**About the recognisers**
- **Whisper ran on a subset.** It covered 210 English files and 27 long clips. Its intervals are wide, but the direction is consistent: denoised audio was worse more often than better on English (9 against 4 files, and 11 against 2).
- **The multilingual Whisper numbers use a pseudo-reference.** They measure agreement with the clean-audio transcript, not accuracy.
- **Without VAD, Whisper hallucinated in the speech-free stretches**, and that includes the clean pseudo-reference.
- **Different recognisers may behave differently**: other Whisper sizes, VAD settings, browser Vosk builds, or cloud ASR. Vosk here is the Python build of the same Kaldi model a browser runs, not the WebAssembly build.

**About the measurements**
- **Short utterances start cold.** Each VoiceBank file is a fresh stream. The warm-start check (a noise-only pre-roll) covers this for Vosk only, not for Whisper.
- **PESQ on the long clips** was run on the whole 2-minute file, outside P.862's intended 8–30 s range. The means and the agreement with Ceva's own output look sane, but per-file PESQ is noisy.
- **Model versions:**
  - DPDFNet baseline as exported by `scripts/export_model.py`: fp32 sha256 `a8011d2b…`, qint8 `3afb0f4c…`.
  - fast-dpdfnet 87b4d58.
  - onnxruntime-web 1.31.1 and onnxruntime 1.23.2.
  - Vosk 0.3.45 with `vosk-model-small-en-us-0.15`.
  - faster-whisper 1.2.1 / CTranslate2 4.9.1, with `Systran/faster-whisper-small` @ 536b066.
  - pesq 0.0.4, pystoi 0.4.1, jiwer 4.0.0.
