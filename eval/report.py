"""Aggregate eval/results/*.json into tables: eval/results/tables.md and eval/results/summary.json.

Also merges eval/work/agree/*.jsonl (py_reference.py) into eval/results/agreement.json, and
scores the ASR hypotheses (asr.py) with jiwer after text normalisation:
  English: lowercase, British->American spelling (Whisper's map), numbers as words
           (num2words), punctuation stripped, apostrophes inside words kept.
  Other languages: casefold, Unicode punctuation and symbols stripped.
WER deltas carry a paired bootstrap 95% interval (files resampled, 2000 draws).
Usage: python eval/report.py
"""

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import jiwer
import numpy as np
from num2words import num2words

HERE = Path(__file__).resolve().parent
DATA, WORK, RESULTS = HERE / "data", HERE / "work", HERE / "results"
VARIANTS = ("noisy", "py_enh_fp32", "js_fp32", "js_qint8", "py_enh_qint8", "ceva_baseline")
LABEL = {"noisy": "Noisy input", "py_enh_fp32": "Python fp32", "js_fp32": "JS fp32", "js_qint8": "JS qint8",
         "py_enh_qint8": "Python qint8", "ceva_baseline": "Ceva's published output",
         "clean": "Clean (floor)"}
METRICS = ("pesq", "stoi", "estoi", "si_snr")
MNAME = {"pesq": "PESQ-WB", "stoi": "STOI", "estoi": "ESTOI", "si_snr": "SI-SNR (dB)"}
COND = ("clean", "noisy", "js_fp32", "js_qint8")
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- text normalisation
_SPELLING_FILE = DATA / "whisper_english_spelling.json"
if not _SPELLING_FILE.exists():
    raise SystemExit(f"{_SPELLING_FILE} missing: run eval/fetch_data.py (the English normaliser needs it)")
SPELLING = json.loads(_SPELLING_FILE.read_text())


def _num(m):
    tok = m.group(0)
    cur = {"$": "dollars", "£": "pounds", "€": "euros"}.get(tok[0])
    if cur:
        tok = tok[1:]
    pct = tok.endswith("%")
    tok = tok.rstrip("%")
    ordinal = re.fullmatch(r"(\d+)(st|nd|rd|th)", tok)
    s = tok.replace(",", "")
    try:
        if ordinal:
            words = num2words(int(ordinal.group(1)), to="ordinal")
        elif re.fullmatch(r"\d+s", s):  # 1990s
            words = num2words(int(s[:-1]), to="year")
            words = words[:-1] + "ies" if words.endswith("y") else words + "s"
        elif re.fullmatch(r"1[1-9]\d\d|20\d\d", s):
            words = num2words(int(s), to="year")
        else:
            words = num2words(float(s) if "." in s else int(s))
    except Exception:
        return " " + tok + " "
    words += " percent" if pct else ""
    words += " " + cur if cur else ""
    return " " + words + " "


def norm_en(t):
    t = t.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"[$£€]?\d[\d,]*(\.\d+)?(st|nd|rd|th|s)?%?", _num, t)
    t = t.replace("&", " and ")
    t = re.sub(r"[^a-z0-9' ]+", " ", t.replace("-", " "))
    t = re.sub(r"(^|\s)'+|'+(\s|$)", " ", t)  # quotes, not apostrophes inside words
    return " ".join(SPELLING.get(w, w) for w in t.split())


def norm_any(t):
    t = unicodedata.normalize("NFC", t).casefold()
    t = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in t)
    return " ".join(t.split())


# ---------------------------------------------------------------- helpers
def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def fmt(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def band_key(set_name, snr):
    return f"{snr:g} dB"


# ---------------------------------------------------------------- quality
def quality(md, summary):
    for s in ("ceva", "vbd", "vbd_remix"):
        p = RESULTS / f"quality_{s}.json"
        if not p.exists():
            continue
        recs = json.loads(p.read_text())
        # Ceva's published output exists for the Spanish clips only: it gets its own table
        variants = [v for v in VARIANTS if v != "ceva_baseline" and any(v in r["variants"] for r in recs)]
        groups = {"all": recs}
        for r in recs:
            groups.setdefault(band_key(s, r["snr"]), []).append(r)
        summ = {}
        md.append(f"\n### Quality: {s} ({len(recs)} files)\n")
        for metric in METRICS:
            rows = []
            for g in sorted(groups, key=lambda g: (g != "all", float(g.split()[0]) if g != "all" else 0)):
                row = [g, len(groups[g])]
                for v in variants:
                    val = mean([r["variants"][v][metric] for r in groups[g] if v in r["variants"]])
                    row.append(fmt(val, 3 if metric in ("stoi", "estoi") else 2))
                    summ.setdefault(metric, {}).setdefault(g, {})[v] = val
                rows.append(row)
            md.append(f"\n**{MNAME[metric]}**\n\n" + table(["SNR", "files"] + [LABEL[v] for v in variants], rows))
        if s == "ceva":
            rows = []
            by_noise = defaultdict(list)
            for r in recs:
                by_noise[r["noise"]].append(r)
            for n in sorted(by_noise):
                four = ("noisy", "py_enh_fp32", "js_fp32", "js_qint8")
                rows.append([n] + [fmt(mean([r["variants"][v]["pesq"] for r in by_noise[n]]), 2) for v in four]
                            + [fmt(mean([r["variants"][v]["stoi"] for r in by_noise[n]]), 3) for v in four]
                            + [fmt(mean([r["variants"][v]["si_snr"] for r in by_noise[n]]), 1) for v in four])
                summ.setdefault("by_noise", {})[n] = {m: {v: mean([r["variants"][v][m] for r in by_noise[n]]) for v in four} for m in ("pesq", "stoi", "si_snr")}
            md.append("\n**By noise scene (all SNRs; noisy / Python fp32 / JS fp32 / JS qint8)**\n\n"
                      + table(["noise", "PESQ", "", "", "", "STOI", "", "", "", "SI-SNR (dB)", "", "", ""], rows))
            base = [r for r in recs if "ceva_baseline" in r["variants"]]
            if base:
                rows = [[LABEL[v]] + [fmt(mean([r["variants"][v][m] for r in base]), 3 if "stoi" in m else 2) for m in METRICS]
                        for v in ("noisy", "py_enh_fp32", "js_fp32", "js_qint8", "ceva_baseline")]
                md.append(f"\n**Spanish clips only ({len(base)}), against Ceva's own published DPDFNet-baseline output**\n\n" + table(["", *[MNAME[m] for m in METRICS]], rows))
        # alignment check
        lags = defaultdict(list)
        for r in recs:
            for v, x in r["variants"].items():
                if v != "noisy":
                    lags[v].append((x["lag_before_shift"], x["residual_lag"]))
        rows = []
        for v, ls in lags.items():
            before = np.array([a for a, _ in ls])
            after = np.array([b for _, b in ls])
            rows.append([LABEL[v], f"{np.median(before):g}", f"{np.mean(before == np.median(before)) * 100:.0f}%", f"{np.median(after):g}", f"{np.mean(after == 0) * 100:.0f}%"])
            summ.setdefault("lag", {})[v] = {"median_before": float(np.median(before)), "frac_at_median": float(np.mean(before == np.median(before))),
                                             "median_after": float(np.median(after)), "frac_zero_after": float(np.mean(after == 0))}
        md.append("\n**Alignment (cross-correlation with the clean reference, ±2000 samples)**\n\n"
                  + table(["output", "lag as trimmed (samples)", "files at that lag", "lag after shift", "files at 0"], rows))
        # as-trimmed vs aligned
        js = [r["variants"]["js_fp32"] for r in recs if "js_fp32" in r["variants"]]
        if js:
            rows = [[MNAME[m], fmt(mean([x["as_trimmed"][m] for x in js]), 3 if "stoi" in m else 2), fmt(mean([x[m] for x in js]), 3 if "stoi" in m else 2)] for m in METRICS]
            md.append("\n**JS fp32 scored with the 320-sample trim only vs re-aligned (+480)**\n\n" + table(["metric", "320 trim (as enhance())", "800 (aligned)"], rows))
            summ["as_trimmed_js_fp32"] = {m: mean([x["as_trimmed"][m] for x in js]) for m in METRICS}
        # loudness
        rows = []
        for g in sorted(groups, key=lambda g: (g != "all", float(g.split()[0]) if g != "all" else 0)):
            x = [r["variants"]["js_fp32"] for r in groups[g] if "js_fp32" in r["variants"]]
            if x:
                rows.append([g, fmt(mean([y["rms_ratio_db"] for y in x]), 1), fmt(mean([y["speech_rms_ratio_db"] for y in x]), 1), fmt(mean([y["speech_vs_clean_rms_db"] for y in x]), 1)])
                summ.setdefault("level_js_fp32", {})[g] = {k: mean([y[k] for y in x]) for k in ("rms_ratio_db", "speech_rms_ratio_db", "speech_vs_clean_rms_db")}
        md.append("\n**Level change, JS fp32 (dB, mean over files)**\n\n" + table(["SNR", "output/input RMS", "output/input RMS, speech frames", "output/clean RMS, speech frames"], rows))
        summary[f"quality_{s}"] = summ


# ---------------------------------------------------------------- agreement
def agreement(md, summary):
    recs = [json.loads(line) for p in sorted((WORK / "agree").glob("*.jsonl")) for line in open(p)] if (WORK / "agree").exists() else []
    if not recs:
        recs = json.loads((RESULTS / "agreement.json").read_text()) if (RESULTS / "agreement.json").exists() else []
    else:
        (RESULTS / "agreement.json").write_text(json.dumps(recs, separators=(",", ":")))
    if not recs:
        return
    rows, summ = [], {}
    for key, label in (("fp32_js_vs_py_stream", "JS fp32 vs Python fp32, same streaming protocol"),
                       ("qint8_js_vs_py_stream", "JS qint8 vs Python qint8, same streaming protocol"),
                       ("fp32_js_vs_py_enhance", "JS fp32 stream vs Python fp32 enhance()"),
                       ("fp32_js_vs_py_enhance_after_1s", "  same, after the first second"),
                       ("qint8_vs_fp32_py_stream", "Python qint8 vs Python fp32 (what 8-bit costs)")):
        for s in ("all", "ceva", "vbd", "vbd_remix"):
            x = [r[key] for r in recs if s == "all" or r["set"] == s]
            if not x:
                continue
            mx = max(y["max_abs"] for y in x)
            snr = np.array([y["snr_db"] for y in x])
            summ.setdefault(key, {})[s] = {"files": len(x), "max_abs_worst": mx, "snr_db_min": float(snr.min()), "snr_db_median": float(np.median(snr))}
            if s == "all":
                rows.append([label, len(x), f"{mx:.2e}", f"{snr.min():.1f}", f"{np.median(snr):.1f}"])
    md.append("\n### JS vs Python agreement, per file\n\n" + table(["comparison", "files", "worst max abs diff", "worst SNR (dB)", "median SNR (dB)"], rows))
    summary["agreement"] = summ


# ---------------------------------------------------------------- ASR
def counts(ref, hyp):
    if not ref:
        return len(hyp.split()), 0
    o = jiwer.process_words(ref, hyp if hyp else "")
    return o.substitutions + o.deletions + o.insertions, o.substitutions + o.deletions + o.hits


def char_counts(ref, hyp):
    if not ref:
        return len(hyp), 0
    o = jiwer.process_characters(ref, hyp if hyp else "")
    return o.substitutions + o.deletions + o.insertions, o.substitutions + o.deletions + o.hits


def max_repeat(text, n=4):
    """How often the most frequent word n-gram occurs: >= 5 flags a Whisper repetition loop."""
    w = text.split()
    if len(w) < n:
        return 0
    c = defaultdict(int)
    for i in range(len(w) - n + 1):
        c[tuple(w[i:i + n])] += 1
    return max(c.values())


def boot(ea, eb, n, iters=2000):
    idx = rng.integers(0, len(n), (iters, len(n)))
    d = eb[idx].sum(1) / n[idx].sum(1) - ea[idx].sum(1) / n[idx].sum(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def asr(md, summary):
    for engine in ("vosk", "whisper", "whisper_vad"):
        for s in ("vbd", "vbd_remix", "ceva"):
            p = RESULTS / f"asr_{engine}_{s}.json"
            if not p.exists():
                continue
            recs = json.loads(p.read_text())
            english = s != "ceva"
            norm = norm_en if english else norm_any
            refs = {"true": [norm(r["text"]) for r in recs]} if english else {}
            refs["pseudo"] = [norm(r["hyp"]["clean"]) for r in recs]
            summ = {}
            for rk, ref in refs.items():
                conds = COND if rk == "true" else COND[1:]
                fn = counts
                err = {c: np.array([fn(ref[i], norm(r["hyp"][c]))[0] for i, r in enumerate(recs)], float) for c in conds}
                n = np.array([counts(ref[i], "")[1] for i in range(len(recs))], float)
                cer = None
                if not english:
                    cerr = {c: np.array([char_counts(ref[i], norm(r["hyp"][c]))[0] for i, r in enumerate(recs)], float) for c in conds}
                    cn = np.array([len(ref[i]) for i in range(len(recs))], float)
                    cer = (cerr, cn)
                groups = {"all": list(range(len(recs)))}
                for i, r in enumerate(recs):
                    groups.setdefault(band_key(s, r["snr"]), []).append(i)
                rows = []
                for g in sorted(groups, key=lambda g: (g != "all", float(g.split()[0]) if g != "all" else 0)):
                    ix = np.array(groups[g])
                    w = {c: float(err[c][ix].sum() / n[ix].sum()) for c in conds}
                    ci32 = boot(err["noisy"][ix], err["js_fp32"][ix], n[ix])
                    ci8 = boot(err["noisy"][ix], err["js_qint8"][ix], n[ix])
                    better = float(np.mean(err["js_fp32"][ix] < err["noisy"][ix]))
                    worse = float(np.mean(err["js_fp32"][ix] > err["noisy"][ix]))
                    entry = {"files": len(ix), "words": float(n[ix].sum()), "wer": w,
                             "delta_js_fp32": w["js_fp32"] - w["noisy"], "ci95_js_fp32": ci32,
                             "delta_js_qint8": w["js_qint8"] - w["noisy"], "ci95_js_qint8": ci8,
                             "files_better_fp32": better, "files_worse_fp32": worse}
                    if cer:
                        cerr, cn = cer
                        entry["cer"] = {c: float(cerr[c][ix].sum() / cn[ix].sum()) for c in conds}
                    summ.setdefault(rk, {})[g] = entry
                    row = [g, len(ix)]
                    row += [f"{w['clean'] * 100:.1f}"] if "clean" in w else []
                    row += [f"{w['noisy'] * 100:.1f}", f"{w['js_fp32'] * 100:.1f}", f"{w['js_qint8'] * 100:.1f}",
                            f"{(w['js_fp32'] - w['noisy']) * 100:+.1f} [{ci32[0] * 100:+.1f}, {ci32[1] * 100:+.1f}]",
                            f"{better * 100:.0f}% / {worse * 100:.0f}%"]
                    if cer:
                        row += [f"{entry['cer']['noisy'] * 100:.1f} → {entry['cer']['js_fp32'] * 100:.1f}"]
                    rows.append(row)
                head = ["SNR", "files"] + (["clean"] if rk == "true" else []) + ["noisy", "JS fp32", "JS qint8", "Δ fp32 − noisy [95% CI]", "files better / worse"]
                head += ["CER noisy → fp32"] if not english else []
                what = "WER % vs true transcripts" if rk == "true" else "WER % vs the clean-audio transcript (pseudo-reference)"
                md.append(f"\n### ASR {engine}, {s}: {what}\n\n" + table(head, rows))
                loop = {c: [max_repeat(norm(r["hyp"][c])) >= 5 for r in recs] for c in COND}
                ok = np.array([not any(loop[c][i] for c in COND) for i in range(len(recs))])
                summ.setdefault(rk + "_loops", {c: int(sum(v)) for c, v in loop.items()})
                if any(any(v) for v in loop.values()) and ok.any():
                    w = {c: float(err[c][ok].sum() / n[ok].sum()) for c in conds}
                    ci = boot(err["noisy"][ok], err["js_fp32"][ok], n[ok])
                    summ[rk + "_without_loop_files"] = {"files": int(ok.sum()), "wer": w, "ci95_js_fp32": ci}
                    md.append("\nRepetition loops (a 4-word phrase repeated ≥ 5 times), files per condition: "
                              + ", ".join(f"{c} {sum(v)}" for c, v in loop.items())
                              + f". Without the {int((~ok).sum())} files that loop in any condition ({int(ok.sum())} left): "
                              + ", ".join(f"{c} {w[c] * 100:.1f}" for c in conds)
                              + f" % WER; Δ fp32 − noisy {(w['js_fp32'] - w['noisy']) * 100:+.1f} [{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}].")
            summary[f"asr_{engine}_{s}"] = summ


def warm(md, summary):
    p = RESULTS / "warm_start_vbd.json"
    if not p.exists():
        return
    recs = json.loads(p.read_text())
    hyps = {r["id"]: r["hyp"] for r in json.loads((RESULTS / "asr_vosk_vbd.json").read_text())}
    text = {it["id"]: it["text"] for it in json.loads((RESULTS / "asr_vosk_vbd.json").read_text())}
    groups = {"all": recs}
    for r in recs:
        groups.setdefault(band_key("vbd", r["snr"]), []).append(r)
    rows, summ = [], {}
    for g in sorted(groups, key=lambda g: (g != "all", float(g.split()[0]) if g != "all" else 0)):
        rs = groups[g]
        e = {}
        for name in ("noisy", "cold", "warm"):
            hyp = {"noisy": lambda r: hyps[r["id"]]["noisy"], "cold": lambda r: hyps[r["id"]]["js_fp32"], "warm": lambda r: r["hyp_warm"]}[name]
            err = np.array([counts(norm_en(text[r["id"]]), norm_en(hyp(r)))[0] for r in rs], float)
            n = np.array([counts(norm_en(text[r["id"]]), "")[1] for r in rs], float)
            e[name] = (err, n)
        w = {k: float(v[0].sum() / v[1].sum()) for k, v in e.items()}
        ci = boot(e["cold"][0], e["warm"][0], e["cold"][1])
        first = {k: sum(r["words"][k]["err_first2"] for r in rs) / max(1, sum(r["words"][k]["n_first2"] for r in rs)) for k in ("noisy", "cold", "warm")}
        rest = {k: sum(r["words"][k]["err_rest"] for r in rs) / max(1, sum(r["words"][k]["n_rest"] for r in rs)) for k in ("noisy", "cold", "warm")}
        pos = {}
        for part in ("first2", "rest"):
            ev = {k: np.array([r["words"][k][f"err_{part}"] for r in rs], float) for k in ("noisy", "cold")}
            nv = np.array([r["words"]["noisy"][f"n_{part}"] for r in rs], float)
            pos[part] = boot(ev["noisy"], ev["cold"], nv)
        q = {k: {m: mean([r["quality"][k][m] for r in rs]) for m in METRICS} for k in ("noisy", "cold", "warm")}
        seg = {k: {part: {m: mean([r["segments"][k][part][m] for r in rs if r["segments"][k][part]]) for m in ("si_snr", "stoi")} for part in ("first_1s", "rest")} for k in ("noisy", "cold", "warm")}
        summ[g] = {"wer": w, "ci95_warm_minus_cold": ci, "err_rate_first2": first, "err_rate_rest": rest,
                   "ci95_cold_minus_noisy_first2": pos["first2"], "ci95_cold_minus_noisy_rest": pos["rest"], "quality": q, "segments": seg}
        rows.append([g, len(rs), f"{w['noisy'] * 100:.1f}", f"{w['cold'] * 100:.1f}", f"{w['warm'] * 100:.1f}",
                     f"{(w['warm'] - w['cold']) * 100:+.1f} [{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]",
                     " / ".join(f"{first[k] * 100:.1f}" for k in ("noisy", "cold", "warm")),
                     f"{(first['cold'] - first['noisy']) * 100:+.1f} [{pos['first2'][0] * 100:+.1f}, {pos['first2'][1] * 100:+.1f}]",
                     " / ".join(f"{rest[k] * 100:.1f}" for k in ("noisy", "cold", "warm")),
                     f"{(rest['cold'] - rest['noisy']) * 100:+.1f} [{pos['rest'][0] * 100:+.1f}, {pos['rest'][1] * 100:+.1f}]",
                     " / ".join(fmt(q[k]["pesq"]) for k in ("noisy", "cold", "warm")),
                     " / ".join(fmt(q[k]["stoi"], 3) for k in ("noisy", "cold", "warm")),
                     " / ".join(fmt(seg[k]["first_1s"]["si_snr"], 1) for k in ("noisy", "cold", "warm")),
                     " / ".join(fmt(seg[k]["rest"]["si_snr"], 1) for k in ("noisy", "cold", "warm"))])
    md.append("\n### Cold vs warm start, VoiceBank+DEMAND, JS fp32 (warm = 2 s of the file's own noise first)\n\n"
              + table(["SNR", "files", "Vosk WER noisy", "cold", "warm", "warm − cold [95% CI]",
                       "err. rate, first 2 words (noisy / cold / warm)", "cold − noisy [95% CI]", "err. rate, rest", "cold − noisy [95% CI]", "PESQ (n/c/w)", "STOI (n/c/w)",
                       "SI-SNR first 1 s (n/c/w)", "SI-SNR rest (n/c/w)"], rows))
    summary["warm_start_vbd"] = summ
    p = RESULTS / "onset_level_vbd.json"
    if p.exists():
        recs = json.loads(p.read_text())
        rows, summ = [], {}
        for g in ("all", 2.5, 7.5, 12.5, 17.5):
            rs = [r for r in recs if g == "all" or r["snr"] == g]
            med = {k: {reg: float(np.median([r[k][reg] for r in rs if r[k][reg] is not None])) for reg in ("lead_db", "onset_db", "later_db")} for k in ("noisy", "cold", "warm")}
            summ[str(g)] = med
            rows.append([g if g == "all" else f"{g:g} dB", len(rs)] + [" / ".join(f"{med[k][reg]:+.2f}" for k in ("noisy", "cold", "warm")) for reg in ("lead_db", "onset_db", "later_db")])
        md.append("\n### Level at speech onsets, VoiceBank+DEMAND (median output/clean, dB; noisy / cold / warm)\n\n"
                  + table(["SNR", "files", "quiet lead-in (20–30 dB below peak)", "first 150 ms of speech", "later speech"], rows))
        summary["onset_level_vbd"] = summ


def main():
    RESULTS.mkdir(exist_ok=True)
    md, summary = ["# Generated tables (eval/report.py)"], {}
    agreement(md, summary)
    quality(md, summary)
    asr(md, summary)
    warm(md, summary)
    (RESULTS / "tables.md").write_text("\n".join(md) + "\n")
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
