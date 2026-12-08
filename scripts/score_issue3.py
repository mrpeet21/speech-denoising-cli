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


def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return re.findall(r"[\w]+", text, flags=re.UNICODE)


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError("reference_text must contain at least one word")
    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        cur = [i]
        for j, hw in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1] / len(ref)


def load_refs(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if "sample_id" not in (rows.fieldnames or []) or "reference_text" not in (rows.fieldnames or []):
            raise SystemExit("Reference CSV needs sample_id and reference_text columns")
        refs = {r["sample_id"]: r["reference_text"].strip() for r in rows}
    return {k: v for k, v in refs.items() if v}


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
    for sample, path, variant, noise, snr in variants:
        segs, _ = model.transcribe(str(path), language=args.language, beam_size=5, vad_filter=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        hypotheses.append({"sample_id": sample, "variant": variant, "noise_type": noise,
                           "snr_db": snr, "wav": path.as_posix(), "hypothesis": text,
                           "wer": round(wer(refs[sample], text), 6) if sample in refs else ""})
    args.results.mkdir(parents=True, exist_ok=True)
    fields = list(hypotheses[0]) if hypotheses else ["sample_id", "variant", "noise_type", "snr_db", "wav", "hypothesis", "wer"]
    with (args.results / "asr_transcripts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(hypotheses)
    if refs:
        with (args.results / "wer.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(hypotheses)
        # Find perceptual/recognition trade-offs and save an auditable shortlist.
        import numpy as np
        import soundfile as sf
        import matplotlib.pyplot as plt
        hyp_index = {(r["sample_id"], r["noise_type"], r["snr_db"], r["variant"]): r
                     for r in hypotheses}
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
            wer_worse = float(out["wer"]) > float(noisy_h["wer"])
            metric_names = [k for k in ("pesq", "stoi") if m.get(f"{k}_output") and m.get(f"{k}_noisy")
                            and float(m[f"{k}_output"]) > float(m[f"{k}_noisy"])]
            if wer_worse and metric_names:
                item = {"sample_id": sample, "noise_type": noise, "snr_db": snr, "method": method,
                        "improved_metrics": ";".join(metric_names), "wer_noisy": noisy_h["wer"],
                        "wer_output": out["wer"], "output_wav": out["wav"]}
                divergences.append(item)
                if len(divergences) <= 10:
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
        with (args.results / "divergence_examples.csv").open("w", encoding="utf-8-sig", newline="") as f:
            dfields = list(divergences[0]) if divergences else ["sample_id", "noise_type", "snr_db", "method", "improved_metrics", "wer_noisy", "wer_output", "output_wav"]
            w = csv.DictWriter(f, fieldnames=dfields); w.writeheader(); w.writerows(divergences)
        (args.results / "divergence_summary.json").write_text(json.dumps({"count": len(divergences), "plots_written": min(10, len(divergences))}, indent=2), encoding="utf-8")
        print(f"Scored {sum(bool(r['wer'] != '') for r in hypotheses)} variants; see {args.results / 'wer.csv'}")
        print(f"PESQ/STOI-up, WER-worse examples: {len(divergences)}; see divergence_examples.csv and spectrogram PNGs")
    else:
        print(f"No references supplied: wrote ASR hypotheses only to {args.results / 'asr_transcripts.csv'}")


if __name__ == "__main__":
    main()
