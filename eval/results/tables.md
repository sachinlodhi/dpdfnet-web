# Generated tables (eval/report.py)

### JS vs Python agreement, per file

| comparison | files | worst max abs diff | worst SNR (dB) | median SNR (dB) |
|---|---|---|---|---|
| JS fp32 vs Python fp32, same streaming protocol | 3377 | 6.88e-06 | 110.4 | 134.5 |
| JS qint8 vs Python qint8, same streaming protocol | 3377 | 5.71e-03 | 49.1 | 67.6 |
| JS fp32 stream vs Python fp32 enhance() | 3377 | 7.09e-02 | 25.8 | 57.8 |
|   same, after the first second | 3377 | 1.18e-02 | 33.1 | 60.3 |
| Python qint8 vs Python fp32 (what 8-bit costs) | 3377 | 5.57e-02 | 28.1 | 53.2 |

### Quality: ceva (81 files)


**PESQ-WB**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 81 | 1.31 | 3.06 | 3.06 | 3.04 | 3.04 |
| 0 dB | 27 | 1.19 | 2.58 | 2.58 | 2.56 | 2.56 |
| 5 dB | 27 | 1.28 | 3.11 | 3.11 | 3.10 | 3.10 |
| 10 dB | 27 | 1.46 | 3.47 | 3.47 | 3.46 | 3.46 |

**STOI**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 81 | 0.828 | 0.912 | 0.912 | 0.912 | 0.912 |
| 0 dB | 27 | 0.737 | 0.857 | 0.857 | 0.857 | 0.857 |
| 5 dB | 27 | 0.841 | 0.924 | 0.924 | 0.924 | 0.924 |
| 10 dB | 27 | 0.906 | 0.956 | 0.956 | 0.956 | 0.956 |

**ESTOI**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 81 | 0.645 | 0.824 | 0.824 | 0.823 | 0.823 |
| 0 dB | 27 | 0.505 | 0.730 | 0.730 | 0.729 | 0.729 |
| 5 dB | 27 | 0.653 | 0.840 | 0.840 | 0.840 | 0.840 |
| 10 dB | 27 | 0.777 | 0.901 | 0.901 | 0.901 | 0.901 |

**SI-SNR (dB)**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 81 | 0.33 | 13.34 | 13.34 | 13.34 | 13.34 |
| 0 dB | 27 | -4.66 | 9.22 | 9.22 | 9.22 | 9.22 |
| 5 dB | 27 | 0.26 | 13.51 | 13.51 | 13.51 | 13.51 |
| 10 dB | 27 | 5.39 | 17.31 | 17.31 | 17.30 | 17.30 |

**By noise scene (all SNRs; noisy / Python fp32 / JS fp32 / JS qint8)**

| noise | PESQ |  |  |  | STOI |  |  |  | SI-SNR (dB) |  |  |  |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| airport | 1.27 | 2.88 | 2.88 | 2.87 | 0.789 | 0.883 | 0.883 | 0.883 | 0.4 | 12.4 | 12.4 | 12.4 |
| car | 1.35 | 3.44 | 3.44 | 3.43 | 0.890 | 0.951 | 0.951 | 0.951 | 0.2 | 14.6 | 14.6 | 14.6 |
| office | 1.28 | 2.79 | 2.79 | 2.79 | 0.821 | 0.909 | 0.909 | 0.909 | 0.5 | 12.4 | 12.4 | 12.5 |
| pub | 1.26 | 2.83 | 2.83 | 2.82 | 0.779 | 0.885 | 0.885 | 0.885 | 0.4 | 12.7 | 12.7 | 12.7 |
| rain | 1.31 | 3.12 | 3.13 | 3.10 | 0.832 | 0.923 | 0.923 | 0.923 | 0.5 | 13.4 | 13.4 | 13.4 |
| restaurant | 1.24 | 2.71 | 2.71 | 2.69 | 0.780 | 0.878 | 0.878 | 0.878 | 0.5 | 12.2 | 12.2 | 12.2 |
| street | 1.21 | 2.98 | 2.98 | 2.95 | 0.769 | 0.880 | 0.880 | 0.880 | 0.1 | 12.8 | 12.8 | 12.8 |
| subway | 1.42 | 3.14 | 3.14 | 3.11 | 0.859 | 0.932 | 0.932 | 0.932 | 0.2 | 13.6 | 13.6 | 13.5 |
| train | 1.43 | 3.61 | 3.61 | 3.61 | 0.930 | 0.970 | 0.970 | 0.970 | 0.2 | 16.0 | 16.0 | 16.0 |

**Spanish clips only (27), against Ceva's own published DPDFNet-baseline output**

|  | PESQ-WB | STOI | ESTOI | SI-SNR (dB) |
|---|---|---|---|---|
| Noisy input | 1.36 | 0.845 | 0.669 | 0.28 |
| Python fp32 | 3.17 | 0.926 | 0.842 | 13.30 |
| JS fp32 | 3.17 | 0.926 | 0.842 | 13.30 |
| JS qint8 | 3.15 | 0.926 | 0.842 | 13.30 |
| Ceva's published output | 3.16 | 0.926 | 0.842 | 13.30 |

**Alignment (cross-correlation with the clean reference, ±2000 samples)**

| output | lag as trimmed (samples) | files at that lag | lag after shift | files at 0 |
|---|---|---|---|---|
| Python fp32 | 480 | 100% | 0 | 100% |
| Python qint8 | 480 | 100% | 0 | 100% |
| JS fp32 | 480 | 100% | 0 | 100% |
| JS qint8 | 480 | 100% | 0 | 100% |
| Ceva's published output | 0 | 100% | 0 | 100% |

**JS fp32 scored with the 320-sample trim only vs re-aligned (+480)**

| metric | 320 trim (as enhance()) | 800 (aligned) |
|---|---|---|
| PESQ-WB | 3.05 | 3.06 |
| STOI | 0.464 | 0.912 |
| ESTOI | 0.395 | 0.824 |
| SI-SNR (dB) | -39.40 | 13.34 |

**Level change, JS fp32 (dB, mean over files)**

| SNR | output/input RMS | output/input RMS, speech frames | output/clean RMS, speech frames |
|---|---|---|---|
| all | -3.6 | -1.4 | -0.3 |
| 0 dB | -6.5 | -2.9 | -0.6 |
| 5 dB | -3.1 | -1.1 | -0.2 |
| 10 dB | -1.2 | -0.4 | -0.1 |

### Quality: vbd (824 files)


**PESQ-WB**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 824 | 1.97 | 2.54 | 2.55 | 2.56 | 2.55 |
| 2.5 dB | 207 | 1.42 | 2.23 | 2.23 | 2.23 | 2.23 |
| 7.5 dB | 206 | 1.76 | 2.54 | 2.54 | 2.54 | 2.54 |
| 12.5 dB | 207 | 2.10 | 2.59 | 2.60 | 2.60 | 2.59 |
| 17.5 dB | 204 | 2.60 | 2.83 | 2.85 | 2.85 | 2.83 |

**STOI**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 824 | 0.921 | 0.917 | 0.917 | 0.917 | 0.917 |
| 2.5 dB | 207 | 0.868 | 0.892 | 0.892 | 0.893 | 0.893 |
| 7.5 dB | 206 | 0.919 | 0.919 | 0.919 | 0.920 | 0.920 |
| 12.5 dB | 207 | 0.940 | 0.922 | 0.921 | 0.922 | 0.922 |
| 17.5 dB | 204 | 0.957 | 0.936 | 0.935 | 0.935 | 0.936 |

**ESTOI**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 824 | 0.787 | 0.828 | 0.828 | 0.828 | 0.828 |
| 2.5 dB | 207 | 0.670 | 0.779 | 0.780 | 0.779 | 0.779 |
| 7.5 dB | 206 | 0.772 | 0.833 | 0.833 | 0.833 | 0.833 |
| 12.5 dB | 207 | 0.827 | 0.837 | 0.837 | 0.837 | 0.838 |
| 17.5 dB | 204 | 0.880 | 0.863 | 0.863 | 0.863 | 0.863 |

**SI-SNR (dB)**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 824 | 8.45 | 18.73 | 18.73 | 18.72 | 18.72 |
| 2.5 dB | 207 | 0.96 | 16.02 | 16.03 | 16.02 | 16.02 |
| 7.5 dB | 206 | 6.03 | 18.45 | 18.45 | 18.44 | 18.45 |
| 12.5 dB | 207 | 10.92 | 19.69 | 19.69 | 19.68 | 19.68 |
| 17.5 dB | 204 | 15.98 | 20.77 | 20.77 | 20.76 | 20.76 |

**Alignment (cross-correlation with the clean reference, ±2000 samples)**

| output | lag as trimmed (samples) | files at that lag | lag after shift | files at 0 |
|---|---|---|---|---|
| Python fp32 | 480 | 100% | 0 | 100% |
| Python qint8 | 480 | 100% | 0 | 100% |
| JS fp32 | 480 | 100% | 0 | 100% |
| JS qint8 | 480 | 100% | 0 | 100% |

**JS fp32 scored with the 320-sample trim only vs re-aligned (+480)**

| metric | 320 trim (as enhance()) | 800 (aligned) |
|---|---|---|
| PESQ-WB | 2.54 | 2.55 |
| STOI | 0.486 | 0.917 |
| ESTOI | 0.317 | 0.828 |
| SI-SNR (dB) | -27.64 | 18.73 |

**Level change, JS fp32 (dB, mean over files)**

| SNR | output/input RMS | output/input RMS, speech frames | output/clean RMS, speech frames |
|---|---|---|---|
| all | -1.1 | -1.0 | -0.1 |
| 2.5 dB | -2.7 | -2.5 | -0.1 |
| 7.5 dB | -1.1 | -1.0 | -0.1 |
| 12.5 dB | -0.4 | -0.4 | -0.1 |
| 17.5 dB | -0.2 | -0.2 | -0.1 |

### Quality: vbd_remix (2472 files)


**PESQ-WB**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 2472 | 1.69 | 2.41 | 2.42 | 2.42 | 2.41 |
| 0 dB | 824 | 1.37 | 2.19 | 2.19 | 2.20 | 2.19 |
| 5 dB | 824 | 1.66 | 2.42 | 2.43 | 2.43 | 2.43 |
| 10 dB | 824 | 2.04 | 2.62 | 2.63 | 2.63 | 2.62 |

**STOI**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 2472 | 0.903 | 0.909 | 0.909 | 0.909 | 0.910 |
| 0 dB | 824 | 0.865 | 0.892 | 0.891 | 0.892 | 0.892 |
| 5 dB | 824 | 0.907 | 0.912 | 0.911 | 0.912 | 0.912 |
| 10 dB | 824 | 0.936 | 0.924 | 0.924 | 0.924 | 0.925 |

**ESTOI**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 2472 | 0.742 | 0.811 | 0.811 | 0.811 | 0.811 |
| 0 dB | 824 | 0.659 | 0.776 | 0.776 | 0.775 | 0.775 |
| 5 dB | 824 | 0.748 | 0.816 | 0.816 | 0.816 | 0.816 |
| 10 dB | 824 | 0.818 | 0.842 | 0.842 | 0.842 | 0.842 |

**SI-SNR (dB)**

| SNR | files | Noisy input | Python fp32 | JS fp32 | JS qint8 | Python qint8 |
|---|---|---|---|---|---|---|
| all | 2472 | 5.00 | 17.69 | 17.69 | 17.69 | 17.69 |
| 0 dB | 824 | -0.00 | 15.75 | 15.75 | 15.75 | 15.75 |
| 5 dB | 824 | 5.00 | 17.86 | 17.86 | 17.86 | 17.86 |
| 10 dB | 824 | 10.00 | 19.46 | 19.45 | 19.45 | 19.45 |

**Alignment (cross-correlation with the clean reference, ±2000 samples)**

| output | lag as trimmed (samples) | files at that lag | lag after shift | files at 0 |
|---|---|---|---|---|
| Python fp32 | 480 | 100% | 0 | 100% |
| Python qint8 | 480 | 100% | 0 | 100% |
| JS fp32 | 480 | 100% | 0 | 100% |
| JS qint8 | 480 | 100% | 0 | 100% |

**JS fp32 scored with the 320-sample trim only vs re-aligned (+480)**

| metric | 320 trim (as enhance()) | 800 (aligned) |
|---|---|---|
| PESQ-WB | 2.41 | 2.42 |
| STOI | 0.482 | 0.909 |
| ESTOI | 0.314 | 0.811 |
| SI-SNR (dB) | -27.63 | 17.69 |

**Level change, JS fp32 (dB, mean over files)**

| SNR | output/input RMS | output/input RMS, speech frames | output/clean RMS, speech frames |
|---|---|---|---|
| all | -1.6 | -1.5 | -0.1 |
| 0 dB | -3.2 | -3.0 | -0.1 |
| 5 dB | -1.3 | -1.2 | -0.1 |
| 10 dB | -0.5 | -0.5 | -0.1 |

### ASR vosk, vbd: WER % vs true transcripts

| SNR | files | clean | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|---|
| all | 824 | 9.1 | 12.8 | 13.0 | 13.2 | +0.2 [-0.5, +1.0] | 11% / 14% |
| 2.5 dB | 207 | 9.6 | 20.6 | 18.1 | 18.4 | -2.5 [-4.7, -0.5] | 23% / 18% |
| 7.5 dB | 206 | 9.4 | 11.7 | 12.8 | 13.0 | +1.0 [-0.2, +2.3] | 10% / 16% |
| 12.5 dB | 207 | 7.4 | 8.7 | 9.1 | 9.2 | +0.3 [-0.8, +1.5] | 8% / 10% |
| 17.5 dB | 204 | 10.2 | 9.8 | 12.0 | 12.2 | +2.1 [+0.9, +3.6] | 4% / 14% |

### ASR vosk, vbd: WER % vs the clean-audio transcript (pseudo-reference)

| SNR | files | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|
| all | 824 | 7.6 | 7.7 | 7.8 | +0.1 [-0.8, +0.9] | 13% / 14% |
| 2.5 dB | 207 | 15.7 | 14.2 | 14.1 | -1.6 [-3.7, +0.7] | 22% / 19% |
| 7.5 dB | 206 | 7.3 | 7.5 | 8.0 | +0.2 [-1.3, +1.7] | 14% / 15% |
| 12.5 dB | 207 | 3.6 | 4.1 | 4.0 | +0.5 [-0.7, +1.7] | 7% / 11% |
| 17.5 dB | 204 | 3.9 | 5.0 | 5.0 | +1.1 [-0.3, +2.6] | 7% / 12% |

### ASR vosk, vbd_remix: WER % vs true transcripts

| SNR | files | clean | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|---|
| all | 2472 | 9.2 | 14.7 | 14.5 | 14.5 | -0.2 [-0.7, +0.3] | 15% / 16% |
| 0 dB | 824 | 9.1 | 20.8 | 18.5 | 18.5 | -2.3 [-3.4, -1.1] | 22% / 17% |
| 5 dB | 824 | 9.2 | 12.9 | 13.6 | 13.5 | +0.7 [-0.1, +1.6] | 12% / 16% |
| 10 dB | 824 | 9.2 | 10.4 | 11.4 | 11.5 | +1.0 [+0.3, +1.6] | 9% / 14% |

### ASR vosk, vbd_remix: WER % vs the clean-audio transcript (pseudo-reference)

| SNR | files | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|
| all | 2472 | 10.0 | 9.6 | 9.6 | -0.4 [-1.0, +0.1] | 16% / 16% |
| 0 dB | 824 | 16.8 | 14.4 | 14.5 | -2.4 [-3.5, -1.4] | 23% / 16% |
| 5 dB | 824 | 8.1 | 8.8 | 8.8 | +0.7 [-0.2, +1.6] | 13% / 17% |
| 10 dB | 824 | 5.0 | 5.5 | 5.5 | +0.5 [-0.2, +1.3] | 10% / 14% |

### ASR whisper, vbd: WER % vs true transcripts

| SNR | files | clean | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|---|
| all | 120 | 3.4 | 4.8 | 6.1 | 6.3 | +1.4 [-0.6, +3.5] | 3% / 8% |
| 2.5 dB | 30 | 4.4 | 8.9 | 10.7 | 11.1 | +1.8 [-2.4, +9.0] | 7% / 7% |
| 7.5 dB | 30 | 3.7 | 5.0 | 6.6 | 6.6 | +1.7 [-3.3, +6.3] | 3% / 13% |
| 12.5 dB | 30 | 4.3 | 4.3 | 5.8 | 5.8 | +1.4 [+0.0, +4.0] | 0% / 7% |
| 17.5 dB | 30 | 1.0 | 0.5 | 1.0 | 1.0 | +0.5 [-1.2, +3.0] | 3% / 3% |

### ASR whisper, vbd: WER % vs the clean-audio transcript (pseudo-reference)

| SNR | files | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|
| all | 120 | 3.1 | 3.4 | 4.0 | +0.3 [-1.6, +2.4] | 5% / 6% |
| 2.5 dB | 30 | 5.4 | 6.3 | 6.8 | +0.9 [-4.4, +7.8] | 10% / 7% |
| 7.5 dB | 30 | 5.0 | 4.6 | 6.2 | -0.4 [-5.3, +3.6] | 10% / 10% |
| 12.5 dB | 30 | 1.0 | 1.4 | 1.4 | +0.5 [+0.0, +1.6] | 0% / 3% |
| 17.5 dB | 30 | 0.5 | 1.0 | 1.0 | +0.5 [+0.0, +1.6] | 0% / 3% |

### ASR whisper, vbd_remix: WER % vs true transcripts

| SNR | files | clean | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|---|
| all | 90 | 2.5 | 4.5 | 5.9 | 6.2 | +1.3 [-1.3, +3.5] | 2% / 12% |
| 0 dB | 30 | 2.5 | 7.5 | 9.5 | 10.6 | +2.0 [-4.7, +8.4] | 3% / 20% |
| 5 dB | 30 | 2.5 | 2.5 | 4.5 | 4.5 | +2.0 [+0.5, +4.1] | 0% / 13% |
| 10 dB | 30 | 2.5 | 3.5 | 3.5 | 3.5 | +0.0 [-1.5, +1.4] | 3% / 3% |

### ASR whisper, vbd_remix: WER % vs the clean-audio transcript (pseudo-reference)

| SNR | files | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse |
|---|---|---|---|---|---|---|
| all | 90 | 2.0 | 3.4 | 3.7 | +1.4 [-1.1, +3.6] | 2% / 12% |
| 0 dB | 30 | 5.1 | 7.1 | 8.1 | +2.0 [-4.4, +9.0] | 3% / 20% |
| 5 dB | 30 | 0.0 | 2.0 | 2.0 | +2.0 [+0.5, +4.0] | 0% / 13% |
| 10 dB | 30 | 1.0 | 1.0 | 1.0 | +0.0 [-1.5, +1.5] | 3% / 3% |

### ASR whisper, ceva: WER % vs the clean-audio transcript (pseudo-reference)

| SNR | files | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse | CER noisy → fp32 |
|---|---|---|---|---|---|---|---|
| all | 27 | 41.0 | 60.3 | 50.1 | +19.3 [+5.1, +36.4] | 30% / 63% | 25.6 → 35.4 |
| 0 dB | 9 | 67.9 | 113.6 | 94.2 | +45.7 [+4.6, +92.7] | 11% / 78% | 39.5 → 66.7 |
| 5 dB | 9 | 43.5 | 59.6 | 48.0 | +16.1 [+1.3, +32.1] | 22% / 78% | 29.8 → 33.7 |
| 10 dB | 9 | 15.5 | 15.4 | 14.2 | -0.1 [-6.1, +5.8] | 56% / 33% | 9.4 → 9.4 |

Repetition loops (a 4-word phrase repeated ≥ 5 times), files per condition: clean 0, noisy 2, js_fp32 5, js_qint8 5. Without the 7 files that loop in any condition (20 left): noisy 20.3, js_fp32 22.8, js_qint8 22.0 % WER; Δ fp32 − noisy +2.4 [-1.9, +6.3].

### ASR whisper_vad, ceva: WER % vs the clean-audio transcript (pseudo-reference)

| SNR | files | noisy | JS fp32 | JS qint8 | Δ fp32 − noisy [95% CI] | files better / worse | CER noisy → fp32 |
|---|---|---|---|---|---|---|---|
| all | 27 | 29.0 | 27.9 | 27.7 | -1.0 [-12.0, +5.8] | 22% / 70% | 17.8 → 15.0 |
| 0 dB | 9 | 37.2 | 43.2 | 42.7 | +6.0 [+1.2, +10.5] | 22% / 67% | 20.6 → 23.2 |
| 5 dB | 9 | 38.4 | 25.2 | 24.7 | -13.2 [-40.9, +3.2] | 33% / 56% | 27.2 → 13.3 |
| 10 dB | 9 | 12.8 | 17.4 | 17.5 | +4.6 [+1.4, +9.2] | 11% / 89% | 6.4 → 9.4 |

Repetition loops (a 4-word phrase repeated ≥ 5 times), files per condition: clean 0, noisy 1, js_fp32 0, js_qint8 0. Without the 1 files that loop in any condition (26 left): noisy 22.5, js_fp32 26.6, js_qint8 26.3 % WER; Δ fp32 − noisy +4.1 [+1.9, +6.7].

### Cold vs warm start, VoiceBank+DEMAND, JS fp32 (warm = 2 s of the file's own noise first)

| SNR | files | Vosk WER noisy | cold | warm | warm − cold [95% CI] | err. rate, first 2 words (noisy / cold / warm) | cold − noisy [95% CI] | err. rate, rest | cold − noisy [95% CI] | PESQ (n/c/w) | STOI (n/c/w) | SI-SNR first 1 s (n/c/w) | SI-SNR rest (n/c/w) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 824 | 12.8 | 13.0 | 13.5 | +0.5 [+0.2, +0.8] | 14.4 / 16.0 / 17.5 | +1.6 [-0.1, +3.3] | 12.2 / 11.9 / 12.1 | -0.2 [-1.1, +0.6] | 1.97 / 2.55 / 2.49 | 0.921 / 0.917 / 0.917 | 9.0 / 19.4 / 19.2 | 8.0 / 18.0 / 18.0 |
| 2.5 dB | 207 | 20.6 | 18.1 | 18.2 | +0.1 [-0.7, +1.0] | 22.2 / 21.3 / 23.2 | -1.0 [-5.8, +3.6] | 20.1 / 17.0 / 16.4 | -3.0 [-5.5, -0.8] | 1.42 / 2.23 / 2.21 | 0.868 / 0.892 / 0.895 | 1.4 / 17.0 / 16.7 | 0.6 / 15.1 / 15.2 |
| 7.5 dB | 206 | 11.7 | 12.8 | 13.1 | +0.4 [-0.2, +1.0] | 13.6 / 14.8 / 16.0 | +1.2 [-1.5, +4.1] | 11.1 / 12.0 / 12.1 | +0.9 [-0.6, +2.6] | 1.76 / 2.54 / 2.48 | 0.919 / 0.919 / 0.920 | 6.8 / 19.4 / 19.2 | 5.6 / 17.6 / 17.6 |
| 12.5 dB | 207 | 8.7 | 9.1 | 9.8 | +0.7 [+0.2, +1.3] | 9.7 / 11.1 / 12.8 | +1.4 [-1.7, +4.3] | 8.4 / 8.3 / 8.7 | -0.1 [-1.3, +1.1] | 2.10 / 2.60 / 2.53 | 0.940 / 0.921 / 0.922 | 11.1 / 19.9 / 19.6 | 10.6 / 19.1 / 19.1 |
| 17.5 dB | 204 | 9.8 | 12.0 | 12.8 | +0.8 [+0.3, +1.5] | 12.3 / 16.9 / 18.1 | +4.7 [+2.5, +7.4] | 9.0 / 10.2 / 10.9 | +1.2 [+0.0, +2.7] | 2.60 / 2.85 / 2.75 | 0.957 / 0.935 / 0.932 | 16.7 / 21.3 / 21.2 | 15.6 / 20.1 / 20.1 |

### Level at speech onsets, VoiceBank+DEMAND (median output/clean, dB; noisy / cold / warm)

| SNR | files | quiet lead-in (20–30 dB below peak) | first 150 ms of speech | later speech |
|---|---|---|---|---|
| all | 824 | +10.81 / -15.55 / -18.16 | +0.24 / -0.05 / -0.07 | +0.32 / -0.08 / -0.08 |
| 2.5 dB | 207 | +18.68 / -17.21 / -20.32 | +1.02 / -0.06 / -0.07 | +1.62 / -0.09 / -0.10 |
| 7.5 dB | 206 | +13.51 / -14.89 / -17.54 | +0.41 / -0.05 / -0.07 | +0.57 / -0.08 / -0.08 |
| 12.5 dB | 207 | +8.89 / -16.16 / -17.63 | +0.13 / -0.04 / -0.05 | +0.19 / -0.07 / -0.08 |
| 17.5 dB | 204 | +5.01 / -14.16 / -17.28 | +0.04 / -0.07 / -0.07 | +0.06 / -0.08 / -0.08 |
