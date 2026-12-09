#!/usr/bin/env python3
"""Распознаем чистые, зашумлённые и обработанные WAV одной моделью faster-whisper.
Для расчёта WER нужны эталонные расшифровки (проверенные человеком).
Автоматические расшифровки используются как результаты распознавания.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path


def normalize(text: str) -> list[str]:
    """Приводит текст к списку токенов для сравнения.
    Нормализует символы юникод, переводит текст в нижний регистр,
    заменяет «ё» на «е» и выделяет последовательности букв, цифр
    и знаков подчёркивания.
    """
    text = unicodedata.normalize("NFKC", text).lower().replace("ё", "е")
    return re.findall(r"[\w]+", text, flags=re.UNICODE)


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """Возвращает минимальное число словесных правок и число слов в эталоне.
    Динамическое программирование находит минимальную сумму вставок,
    удалений и замен. WER равен этому числу, делённому на длину эталона.
    """
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError("Поле reference_text должно содержать хотя бы одно слово")

    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        cur = [i]
        for j, hw in enumerate(hyp, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1], len(ref)


def load_refs(path: Path) -> dict[str, str]:
    """Загружает эталонные расшифровки из CSV по идентификаторам записей.
    Проверяет наличие столбцов sample_id и reference_text.
    Строки с пустой расшифровкой исключаются из расчёта WER.
    """
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        fields = rows.fieldnames or []
        if "sample_id" not in fields or "reference_text" not in fields:
            raise SystemExit(
                "В CSV с эталонными расшифровками нужны столбцы "
                "sample_id и reference_text"
            )
        refs = {r["sample_id"]: r["reference_text"].strip() for r in rows}
    return {k: v for k, v in refs.items() if v}


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    """Записывает строки в CSV с заданным порядком столбцов."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize_wer(index: dict, counts: dict) -> tuple[list[dict], list[dict]]:
    """Готовит сводку WER по условиям шума и список примеров для прослушивания.
    В сводку попадают записи, для которых WER рассчитан во всех четырёх
    вариантах. Для каждого варианта суммирует ошибки и делит их на общее
    число эталонных слов. В списке для прослушивания сравнивает каждый
    доступный обработанный вариант с его зашумлённой версией.
    """
    variants = ("clean", "noisy", "first_0p5s", "vad_pauses")
    totals = defaultdict(lambda: [0, 0, 0])
    candidates = []

    for sample, noise, snr, variant in sorted(counts):
        if variant != "noisy":
            continue

        keys = [
            (sample, "", "", "clean"),
            *((sample, noise, snr, method) for method in variants[1:]),
        ]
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
                "sample_id": sample,
                "noise_type": noise,
                "snr_db": snr,
                "method": key[3],
                "outcome": outcome,
                "wer_change": round(delta / words, 6),
                "clean_wav": index[keys[0]]["wav"],
                "noisy_wav": index[noisy_key]["wav"],
                "output_wav": index[key]["wav"],
            })

    summary = [
        {
            "noise_type": noise,
            "snr_db": snr,
            "variant": method,
            "samples": samples,
            "word_errors": errors,
            "reference_words": words,
            "wer": round(errors / words, 6),
        }
        for (noise, snr, method), (errors, words, samples) in sorted(totals.items())
    ]
    return summary, candidates


def main() -> None:
    """Распознаёт все варианты записей одной моделью с одинаковыми настройками.
    Всегда сохраняет результаты распознавания. При наличии эталонов
    считает WER, формирует сводку и подбирает примеры для прослушивания.
    Если в таблице есть PESQ и STOI, ищет случаи, когда хотя бы одна из
    этих метрик выросла, а WER ухудшился, и строит до десяти спектрограмм.
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "results", type=Path,
        help="каталог с результатами прогона issue3_experiment.py",
    )
    ap.add_argument(
        "--references", type=Path,
        help="CSV с проверенными эталонами. Без него сохраняются только результаты распознавания",
    )
    ap.add_argument(
        "--model", default="small",
        help="имя или путь к модели faster-whisper, общей для всех вариантов",
    )
    ap.add_argument("--language", default="ru", help="код языка записей (по умолчанию ru)")
    ap.add_argument("--device", default="cpu", help="устройство для распознавания (по умолчанию cpu)")
    ap.add_argument(
        "--compute-type", default="int8",
        help="тип вычислений модели (по умолчанию int8)",
    )
    args = ap.parse_args()

    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise SystemExit(
            "Установите faster-whisper командой pip install faster-whisper"
        ) from e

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
        segs, _ = model.transcribe(
            str(path), language=args.language, beam_size=5, vad_filter=False
        )
        text = " ".join(s.text.strip() for s in segs).strip()
        score = ""
        if sample in refs:
            errors, words = word_errors(refs[sample], text)
            counts[sample, noise, snr, variant] = (errors, words)
            score = round(errors / words, 6)

        hypotheses.append({
            "sample_id": sample,
            "variant": variant,
            "noise_type": noise,
            "snr_db": snr,
            "wav": path.as_posix(),
            "hypothesis": text,
            "wer": score,
        })

    args.results.mkdir(parents=True, exist_ok=True)
    fields = list(hypotheses[0]) if hypotheses else [
        "sample_id", "variant", "noise_type", "snr_db", "wav", "hypothesis", "wer",
    ]
    write_csv(args.results / "asr_transcripts.csv", fields, hypotheses)

    if refs:
        write_csv(args.results / "wer.csv", fields, hypotheses)
        hyp_index = {
            (r["sample_id"], r["noise_type"], r["snr_db"], r["variant"]): r
            for r in hypotheses
        }
        summary, candidates = summarize_wer(hyp_index, counts)
        write_csv(
            args.results / "wer_summary.csv",
            ["noise_type", "snr_db", "variant", "samples", "word_errors", "reference_words", "wer"],
            summary,
        )
        write_csv(
            args.results / "listening_candidates.csv",
            ["sample_id", "noise_type", "snr_db", "method", "outcome", "wer_change",
             "clean_wav", "noisy_wav", "output_wav"],
            candidates,
        )

        metric_index = {}
        metrics_path = args.results / "metrics.csv"
        if metrics_path.exists():
            with metrics_path.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    key = (r["sample_id"], r["noise_type"], r["snr_db_requested"], r["method"])
                    metric_index[key] = r

        divergences = []
        for sample, noise, snr, method in sorted(metric_index):
            m = metric_index[(sample, noise, snr, method)]
            out = hyp_index.get((sample, noise, snr, method))
            noisy_h = hyp_index.get((sample, noise, snr, "noisy"))
            if not out or not noisy_h or out["wer"] == "" or noisy_h["wer"] == "":
                continue

            wer_worse = (
                counts[sample, noise, snr, method][0]
                > counts[sample, noise, snr, "noisy"][0]
            )
            metric_names = [
                k for k in ("pesq", "stoi")
                if m.get(f"{k}_output") and m.get(f"{k}_noisy")
                and float(m[f"{k}_output"]) > float(m[f"{k}_noisy"])
            ]
            if wer_worse and metric_names:
                divergences.append({
                    "sample_id": sample,
                    "noise_type": noise,
                    "snr_db": snr,
                    "method": method,
                    "improved_metrics": ";".join(metric_names),
                    "wer_noisy": noisy_h["wer"],
                    "wer_output": out["wer"],
                    "output_wav": out["wav"],
                })
                if len(divergences) <= 10:
                    import matplotlib.pyplot as plt
                    import soundfile as sf

                    clean_path = args.results / "clean" / f"{sample}.wav"
                    noisy_path = args.results / "noisy" / f"{noise}_snr{snr}" / f"{sample}.wav"
                    out_path = Path(out["wav"])
                    signals = [
                        ("Чистая запись", *sf.read(clean_path)),
                        ("Зашумлённая запись", *sf.read(noisy_path)),
                        ("После шумоподавления", *sf.read(out_path)),
                    ]
                    noise_label = {"white": "белый шум", "pink": "розовый шум"}.get(noise, noise)
                    method_label = {
                        "first_0p5s": "оценка по первым 0,5 с",
                        "vad_pauses": "оценка по паузам VAD",
                    }.get(method, method)

                    fig, axes = plt.subplots(3, 1, figsize=(10, 7), constrained_layout=True)
                    for ax, (label, y, sr) in zip(axes, signals):
                        ax.specgram(y, NFFT=512, Fs=sr, noverlap=384, cmap="magma")
                        ax.set_title(label)
                        ax.set_ylabel("Частота, Гц")
                    axes[-1].set_xlabel("Время, с")
                    fig.suptitle(f"Запись {sample} | {noise_label}, SNR {snr} дБ | {method_label}")
                    fig.savefig(
                        args.results / f"divergence_{sample}_{noise}_{snr}_{method}.png",
                        dpi=140,
                    )
                    plt.close(fig)

        write_csv(
            args.results / "divergence_examples.csv",
            ["sample_id", "noise_type", "snr_db", "method", "improved_metrics",
             "wer_noisy", "wer_output", "output_wav"],
            divergences,
        )
        plots_written = min(10, len(divergences))
        (args.results / "divergence_summary.json").write_text(
            json.dumps({"count": len(divergences), "plots_written": plots_written}, indent=2),
            encoding="utf-8",
        )
        scored = sum(r["wer"] != "" for r in hypotheses)
        print(f"Число вариантов с рассчитанным WER — {scored}. Таблица: {args.results / 'wer.csv'}")
        print(
            f"Случаев, где PESQ или STOI выросли, а WER ухудшился: {len(divergences)}. "
            f"Список сохранён в divergence_examples.csv. Спектрограмм сохранено: {plots_written}."
        )
    else:
        print(
            "Эталонные расшифровки не указаны или пусты. "
            f"Результаты распознавания сохранены в {args.results / 'asr_transcripts.csv'}."
        )


if __name__ == "__main__":
    main()
