# Listening samples

Noisy speech in four languages, before and after dpdfnet-web's default 8-bit model (`qint8`). GitHub downloads
`.wav` files rather than playing them; [index.html](index.html), live at
<https://sachinlodhi.github.io/dpdfnet-web/samples/>, has players for each pair.

| sample | before | after | SI-SNR against the clean speech |
|---|---|---|---|
| English, street | [noisy](english-street-noisy.wav) | [denoised](english-street-denoised.wav) | 4.7 → 12.5 dB |
| English, restaurant | [noisy](english-restaurant-noisy.wav) | [denoised](english-restaurant-denoised.wav) | 4.6 → 13.1 dB |
| Hindi, street | [noisy](hindi-street-noisy.wav) | [denoised](hindi-street-denoised.wav) | 4.6 → 13.0 dB |
| Hindi, restaurant | [noisy](hindi-restaurant-noisy.wav) | [denoised](hindi-restaurant-denoised.wav) | 4.6 → 11.0 dB |
| French, street | [noisy](french-street-noisy.wav) | [denoised](french-street-denoised.wav) | 2.2 → 13.6 dB |
| Spanish, restaurant | [noisy](spanish-restaurant-noisy.wav) | [denoised](spanish-restaurant-denoised.wav) | 2.5 → 12.2 dB |
| Spanish, car | [noisy](spanish-car-noisy.wav) | [denoised](spanish-car-denoised.wav) | 4.0 → 12.5 dB |
| French, train | [noisy](french-train-noisy.wav) | [denoised](french-train-denoised.wav) | 3.5 → 15.1 dB |

All files are 16 kHz mono 16-bit WAV, 10 to 12.5 s long. [manifest.json](manifest.json) gives each pair's exact
source, and the sentence spoken in the English and Hindi ones.

## French and Spanish: real noisy recordings

These are excerpts of noisy recordings from Ceva's
[DPDFNet evaluation set](https://huggingface.co/datasets/Ceva-IP/DPDFNet_EvalSet) (Apache-2.0), revision
`24866d8ae065f0518aef0f5f0c6200f31166af98`, the revision the evaluation in [REPORT.md](../REPORT.md) uses. Each
source is a long clip (about 2 minutes) at a labelled SNR of 5 dB. They were chosen by rule, not by ear:

- **Scenes:** four everyday scenes (street, restaurant, car, train) at 5 dB.
- **Clip:** in each scene, the French, German or Spanish clip whose PESQ-WB gain is closest to the median gain
  over all 81 evaluated clips (1.83, from `eval/results/quality_ceva.json`). So these are typical results,
  not the best ones.
- **Excerpt:** the 10 seconds with the most speech in the clip's clean reference, starting at least 20 s in.
  The clips have long speech-free stretches by design, so some excerpts are mostly noise.

## English and Hindi: clean speech mixed with the same noise

Ceva's set has no English or Hindi, so these are mixed here:

- **Speech:** one sentence from the test split of Google's [FLEURS](https://huggingface.co/datasets/google/fleurs)
  (CC BY 4.0), revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. One female and one male speaker per language.
- **Noise:** the street and restaurant noise of the French street and Spanish restaurant recordings above, taken
  as the noisy recording minus its clean reference. (Ceva's mixtures are additive: the clean speech appears in
  them at a gain of 1.000.)
- **Mix:** the sentence at −26 dBFS and the noise scaled so that, over the sentence, speech energy is 5 dB above
  noise energy. Five seconds of noise come first, so the denoiser is already running when the speech starts, as
  it would be in a live stream. The excerpt keeps 0.5 s either side of the sentence.
- **Which sentence:** in each language, the first female and the first male test utterance of 9 to 12 s in the
  archive's order whose recording is clean enough to serve as the reference. That means:
  - its quietest frames are at least 30 dB below its loudest, and
  - the model leaves it nearly unchanged when no noise is added (SI-SNR of at least 15 dB against itself).

  This rule skipped five recordings, all listed in `manifest.json`:
  - one Hindi and two English recordings with their own background noise;
  - two English male recordings that the model changed noticeably with no noise added (SI-SNR 6.1 and 8.8 dB).
    Either these carry room echo, or the model does less well on these voices. This check favours voices the
    model handles well, which is why the skipped files are named.

## How they were made

```sh
node scripts/make_samples.mjs
```

The script downloads what it needs (about 40 MB, cached in `.cache/samples/`). For FLEURS it reads the
language's test archive only until it has found its sentences. It denoises each whole noisy signal with
`denoiseArray` from `dpdfnet-web/node`, as a stream would see it. Then it cuts the same window from the noisy
and denoised audio, with a 20 ms fade in and out against clicks. No gain or other processing is applied after
denoising. The SI-SNR column compares each excerpt with the same window of the clean speech.

## Videos for the README

GitHub plays uploaded video, not audio, inline in a README. So each pair is also a short video: the noisy
excerpt, then the denoised one, under a spectrogram of both with a moving playhead. The audio is these WAV
files, resampled to 48 kHz AAC.

```sh
python3 scripts/make_sample_videos.py        # writes .cache/sample-videos/*.mp4 (needs numpy, scipy, matplotlib, ffmpeg)
```

The videos are uploaded to GitHub (dropped into an issue comment box, which gives a `user-attachments` URL) and
linked from the README; they are not committed.
