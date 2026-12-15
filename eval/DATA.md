# Evaluation data

Nothing here is committed: `eval/data/` and `eval/work/` are git-ignored. `python eval/fetch_data.py`
downloads and prepares everything below (about 1.1 GB on disk after preparation, ~470 MB downloaded
from Edinburgh DataShare and ~750 MB from Hugging Face), and writes `eval/data/manifest.json`.

## 1. DPDFNet evaluation set, subset (`eval/data/ceva/`): quality

- Source: [`Ceva-IP/DPDFNet_EvalSet`](https://huggingface.co/datasets/Ceva-IP/DPDFNet_EvalSet) on Hugging Face,
  pinned to revision `24866d8ae065f0518aef0f5f0c6200f31166af98`. Licence: **Apache-2.0**. Made by Ceva for the
  DPDFNet paper (Rika, Sapir, Gus, "DPDFNet: Boosting DeepFilterNet2 via Dual-Path RNN", 2025).
- The full set is 324 long clips (12 languages x 9 noise scenes x SNR 0/5/10 dB, ~13.5 h, 28 GB with every
  model's outputs). It has **no English and no transcripts**.
- Subset used: **Spanish, French and German x all 9 scenes (airport, car, office, pub, rain, restaurant,
  street, subway, train) x SNR 0/5/10 dB = 81 clips**, 112–139 s each, 2.79 h in total, 16 kHz mono 16-bit.
  For each clip: `Noisy/…_noisy.wav` and `Clean/…_clean.wav`, plus, for the 27 Spanish clips,
  `Baseline/…_baseline.wav`, Ceva's own published output of the DPDFNet baseline model (the model this
  port runs), used as an independent anchor. ~750 MB.
- The SNR labels are Ceva's. The clips contain speech-free stretches, so the energy ratio over a whole
  clip is lower than its label (about −4 dB for an "SNR 0" clip).

## 2. VoiceBank+DEMAND test set (`eval/data/vbd/`): quality and speech recognition

- Source: C. Valentini-Botinhao, *Noisy speech database for training speech enhancement algorithms and
  TTS models*, University of Edinburgh, 2017, <https://doi.org/10.7488/ds/2117>
  (DataShare item [10283/2791](https://datashare.ed.ac.uk/handle/10283/2791)). Licence: **CC BY 4.0**.
- Files: `clean_testset_wav.zip` (154 MB), `noisy_testset_wav.zip` (~170 MB), `testset_txt.zip`
  (transcripts), `logfiles.zip` (per-utterance noise type and SNR).
- 824 English utterances (2 speakers, p232 and p257), recorded at 48 kHz, **resampled to 16 kHz mono**
  with `scipy.signal.resample_poly(x, 1, 3)` and stored as 16-bit PCM. Native SNRs 2.5 / 7.5 / 12.5 /
  17.5 dB with DEMAND noises (bus, cafe, living, office, psquare). The zips are deleted after extraction.

## 3. Low-SNR English re-mix (`eval/data/vbd_remix/`): speech recognition at 0/5/10 dB

- Derived from item 2 (same CC BY 4.0 terms): for each of the 824 test utterances, its noise is
  `noisy − clean` (the 16 kHz signals; the set's mixtures are additive and sample-aligned), rescaled so the
  energy ratio clean/noise over the utterance is 0, 5 and 10 dB, and added back to the clean utterance:
  2472 files. A mixture that would clip is scaled down (the gain is in the manifest as `ref_gain`; all
  quality metrics are scale-invariant). Same transcripts as item 2.
- Note the SNR definitions differ: VoiceBank+DEMAND's labels are not plain energy ratios, so a "5 dB"
  re-mix is not identical in difficulty to a 7.5 dB native file minus 2.5 dB.

## 4. Text normalisation map (`eval/data/whisper_english_spelling.json`)

- Whisper's British→American spelling map, `whisper/normalizers/english.json` at tag `v20240930` of
  [openai/whisper](https://github.com/openai/whisper). Licence: **MIT** (Copyright (c) 2022 OpenAI).
  Applied to references and hypotheses alike, so VCTK's British spellings do not count as errors.

## Models (in `eval/work/models/`, not committed)

| model | where | licence | size |
|---|---|---|---|
| DPDFNet baseline, chunked ONNX (`dpdfnet_bt_fp32.onnx`, `dpdfnet_bt_t10_qint8.onnx`) | `models/` (from `scripts/export_model.py`) | Apache-2.0 (Ceva; fast-dpdfnet) | 8.7 MB / 3.1 MB |
| Vosk `vosk-model-small-en-us-0.15` | <https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip> (the run used a repackaged local copy; its files are byte-identical to this zip, checked with `diff -r`) | Apache-2.0 (Alpha Cephei) | 40 MB |
| faster-whisper small (CTranslate2 conversion of OpenAI Whisper small) | Hugging Face [`Systran/faster-whisper-small`](https://huggingface.co/Systran/faster-whisper-small) @ `536b0662742c02347bc0e980a01041f333bce120` | MIT | 484 MB (`model.bin`, float16, run as int8) |

## Re-download

```bash
python eval/fetch_data.py                       # data (resumes; skips files already there)
curl -LO https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip && unzip -d eval/work/models vosk-model-small-en-us-0.15.zip
# sha256 of the zip on 2026-12-14: 30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498
python -c "from huggingface_hub import snapshot_download as s; s('Systran/faster-whisper-small', revision='536b0662742c02347bc0e980a01041f333bce120', local_dir='eval/work/models/faster-whisper-small')"
```
