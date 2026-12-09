#!/usr/bin/env python3
"""Run one fixed faster-whisper model on clean/noisy/processed WAVs and score WER.

References must be human-verified. ASR hypotheses are never used as references.
"""
from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from pathlib import Path
import json
from collections import defaultdict


def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return re.findall(r"[\w]+", text, flags=re.UNICODE)


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError("reference_text must contain at least one word")
    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        cur = [i]
        for j, hw in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1], len(ref)


def load_refs(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if "sample_id" not in (rows.fieldnames or []) or "reference_text" not in (rows.fieldnames or []):
            raise SystemExit("Reference CSV needs sample_id and reference_text columns")
        refs = {r["sample_id"]: r["reference_text"].strip() for r in rows}
    return {k: v for k, v in refs.items() if v}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize_wer(index: dict, counts: dict) -> tuple[list[dict], list[dict]]:
    variants = ("clean", "noisy", "first_0p5s", "vad_pauses")
    totals = defaultdict(lambda: [0, 0, 0])
    candidates = []
    for sample, noise, snr, variant in sorted(counts):
        if variant != "noisy":
            continue
        keys = [(sample, "", "", "clean"), *((sample, noise, snr, method) for method in variants[1:])]
        if all(key in counts for key in keys):
            for key, method in zip(keys, variants):
                errors, words = counts[key]
                total = totals[noise, snr, method]
                total[0] += errors
                total[1] += words
                total[2] += 1

        if keys[0] not in index:
            continue
        noisy_key = (sample, noise, snr, "noisy")
        noisy_errors, words = counts[noisy_key]
        for key in keys[2:]:
            if key not in counts:
                continue
            delta = counts[key][0] - noisy_errors
            outcome = "improved" if delta < 0 else "worsened" if delta > 0 else "unchanged"
            candidates.append({
                "sample_id": sample, "noise_type": noise, "snr_db": snr, "method": key[3],
                "outcome": outcome, "wer_change": round(delta / words, 6),
                "clean_wav": index[keys[0]]["wav"], "noisy_wav": index[noisy_key]["wav"],
                "output_wav": index[key]["wav"],
            })

    summary = [
        {"noise_type": noise, "snr_db": snr, "variant": method, "samples": samples,
         "word_errors": errors, "reference_words": words, "wer": round(errors / words, 6)}
        for (noise, snr, method), (errors, words, samples) in sorted(totals.items())
    ]
    return summary, candidates


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path, help="experiment output directory from issue3_experiment.py")
    ap.add_argument("--references", type=Path, help="verified transcript_template CSV; omit to generate hypotheses only")
    ap.add_argument("--model", default="small", help="faster-whisper model name/path (fixed across all variants)")
    ap.add_argument("--language", default="ru")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute-type", default="int8")
    args = ap.parse_args()
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise SystemExit("Install faster-whisper first: pip install faster-whisper") from e
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    refs = load_refs(args.references) if args.references else {}
    variants: list[tuple[str, Path, str, str, str]] = []
    for p in sorted((args.results / "clean").glob("*.wav")):
        variants.append((p.stem, p, "clean", "", ""))
    for p in sorted((args.results / "noisy").glob("*/*.wav")):
        cond = p.parent.name
        noise, _, snr = cond.partition("_snr")
        variants.append((p.stem, p, "noisy", noise, snr))
    for p in sorted((args.results / "processed").glob("*/*/*.wav")):
        cond, method = p.parent.parent.name, p.parent.name
        noise, _, snr = cond.partition("_snr")
        variants.append((p.stem, p, method, noise, snr))
    hypotheses = []
    counts = {}
    for sample, path, variant, noise, snr in variants:
        segs, _ = model.transcribe(str(path), language=args.language, beam_size=5, vad_filter=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        score = ""
        if sample in refs:
            errors, words = word_errors(refs[sample], text)
            counts[sample, noise, snr, variant] = (errors, words)
            score = round(errors / words, 6)
        hypotheses.append({"sample_id": sample, "variant": variant, "noise_type": noise,
                           "snr_db": snr, "wav": path.as_posix(), "hypothesis": text, "wer": score})
    args.results.mkdir(parents=True, exist_ok=True)
    fields = list(hypotheses[0]) if hypotheses else ["sample_id", "variant", "noise_type", "snr_db", "wav", "hypothesis", "wer"]
    write_csv(args.results / "asr_transcripts.csv", fields, hypotheses)
    if refs:
        write_csv(args.results / "wer.csv", fields, hypotheses)
        hyp_index = {(r["sample_id"], r["noise_type"], r["snr_db"], r["variant"]): r
                     for r in hypotheses}
        summary, candidates = summarize_wer(hyp_index, counts)
        write_csv(args.results / "wer_summary.csv",
                  ["noise_type", "snr_db", "variant", "samples", "word_errors", "reference_words", "wer"],
                  summary)
        write_csv(args.results / "listening_candidates.csv",
                  ["sample_id", "noise_type", "snr_db", "method", "outcome", "wer_change",
                   "clean_wav", "noisy_wav", "output_wav"], candidates)
        metric_index = {}
        metrics_path = args.results / "metrics.csv"
        if metrics_path.exists():
            with metrics_path.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    metric_index[(r["sample_id"], r["noise_type"], r["snr_db_requested"], r["method"])] = r
        divergences = []
        for sample, noise, snr, method in sorted(metric_index):
            m = metric_index[(sample, noise, snr, method)]
            out = hyp_index.get((sample, noise, snr, method))
            noisy_h = hyp_index.get((sample, noise, snr, "noisy"))
            if not out or not noisy_h or out["wer"] == "" or noisy_h["wer"] == "":
                continue
            wer_worse = counts[sample, noise, snr, method][0] > counts[sample, noise, snr, "noisy"][0]
            metric_names = [k for k in ("pesq", "stoi") if m.get(f"{k}_output") and m.get(f"{k}_noisy")
                            and float(m[f"{k}_output"]) > float(m[f"{k}_noisy"])]
            if wer_worse and metric_names:
                item = {"sample_id": sample, "noise_type": noise, "snr_db": snr, "method": method,
                        "improved_metrics": ";".join(metric_names), "wer_noisy": noisy_h["wer"],
                        "wer_output": out["wer"], "output_wav": out["wav"]}
                divergences.append(item)
                if len(divergences) <= 10:
                    import matplotlib.pyplot as plt
                    import soundfile as sf

                    clean_path = args.results / "clean" / f"{sample}.wav"
                    noisy_path = args.results / "noisy" / f"{noise}_snr{snr}" / f"{sample}.wav"
                    out_path = Path(out["wav"])
                    signals = [("clean", *sf.read(clean_path)), ("noisy", *sf.read(noisy_path)),
                               ("processed", *sf.read(out_path))]
                    fig, axes = plt.subplots(3, 1, figsize=(10, 7), constrained_layout=True)
                    for ax, (label, y, sr) in zip(axes, signals):
                        ax.specgram(y, NFFT=512, Fs=sr, noverlap=384, cmap="magma")
                        ax.set_title(label); ax.set_ylabel("Hz")
                    axes[-1].set_xlabel("Time (s)")
                    fig.suptitle(f"{sample} | {noise} {snr} dB | {method}")
                    fig.savefig(args.results / f"divergence_{sample}_{noise}_{snr}_{method}.png", dpi=140)
                    plt.close(fig)
        write_csv(args.results / "divergence_examples.csv",
                  ["sample_id", "noise_type", "snr_db", "method", "improved_metrics",
                   "wer_noisy", "wer_output", "output_wav"], divergences)
        (args.results / "divergence_summary.json").write_text(json.dumps({"count": len(divergences), "plots_written": min(10, len(divergences))}, indent=2), encoding="utf-8")
        print(f"Scored {sum(bool(r['wer'] != '') for r in hypotheses)} variants; see {args.results / 'wer.csv'}")
        print(f"PESQ/STOI-up, WER-worse examples: {len(divergences)}; see divergence_examples.csv and spectrogram PNGs")
    else:
        print(f"No references supplied: wrote ASR hypotheses only to {args.results / 'asr_transcripts.csv'}")


if __name__ == "__main__":
    main()
