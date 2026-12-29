# Listening samples

Four 10-second excerpts of noisy speech, before and after dpdfnet-web's default 8-bit model (`qint8`).
GitHub downloads `.wav` files rather than playing them; [index.html](index.html), live at
<https://sachinlodhi.github.io/dpdfnet-web/samples/>, has players for each pair.

| scene | language | excerpt of the source | before | after | SI-SNR against the clean reference |
|---|---|---|---|---|---|
| street | French | 92.5–102.5 s | [street-noisy.wav](street-noisy.wav) | [street-denoised.wav](street-denoised.wav) | 2.2 → 13.6 dB |
| restaurant | Spanish | 105–115 s | [restaurant-noisy.wav](restaurant-noisy.wav) | [restaurant-denoised.wav](restaurant-denoised.wav) | 2.5 → 12.2 dB |
| car | Spanish | 25–35 s | [car-noisy.wav](car-noisy.wav) | [car-denoised.wav](car-denoised.wav) | 4.0 → 12.5 dB |
| train | French | 113.5–123.5 s | [train-noisy.wav](train-noisy.wav) | [train-denoised.wav](train-denoised.wav) | 3.5 → 15.1 dB |

All files are 16 kHz mono 16-bit WAV.

## Where they come from

The noisy recordings are from Ceva's [DPDFNet evaluation set](https://huggingface.co/datasets/Ceva-IP/DPDFNet_EvalSet)
(Apache-2.0), revision `24866d8ae065f0518aef0f5f0c6200f31166af98`, the same revision the evaluation in
[REPORT.md](../REPORT.md) uses. Each is a long clip (about 2 minutes) at a labelled SNR of 5 dB:

- `Noisy/french_street_snr5_rt60none_0_mixture_noisy.wav`
- `Noisy/spanish_restaurant_snr5_rt60none_0_mixture_noisy.wav`
- `Noisy/spanish_car_snr5_rt60none_0_mixture_noisy.wav`
- `Noisy/french_train_snr5_rt60none_0_mixture_noisy.wav`

## How they were picked

They were chosen by rule, not by ear:

- **Scenes:** four everyday scenes (street, restaurant, car, train) at 5 dB.
- **Clip:** in each scene, the French, German or Spanish clip whose PESQ-WB gain is closest to the median gain
  over all 81 evaluated clips (1.83, from `eval/results/quality_ceva.json`). So these are typical results,
  not the best ones.
- **Excerpt:** the 10 seconds with the most speech in the clip's clean reference, starting at least 20 s in.
  The clips have long speech-free stretches by design, so some excerpts are mostly noise.

## How they were made

```sh
node scripts/make_samples.mjs
```

The script downloads the noisy and clean recordings (about 32 MB, cached in `.cache/samples/`). It denoises each
whole noisy recording with `denoiseArray` from `dpdfnet-web/node`, as a stream would see it. Then it cuts the same
window from the noisy and denoised audio, with a 20 ms fade in and out against clicks. No gain or other
processing is applied. The SI-SNR column compares each excerpt with the same window of the clean reference.

## Videos for the README

GitHub plays uploaded video, not audio, inline in a README. So each pair is also a 20 s video: the noisy excerpt,
then the denoised one, under a spectrogram of both with a moving playhead. The audio is these WAV files,
resampled to 48 kHz AAC.

```sh
python3 scripts/make_sample_videos.py        # writes .cache/sample-videos/*.mp4 (needs numpy, scipy, matplotlib, ffmpeg)
```

The videos are uploaded to GitHub (dropped into an issue comment box, which gives a `user-attachments` URL) and
linked from the README; they are not committed.
