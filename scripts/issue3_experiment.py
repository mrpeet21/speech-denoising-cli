"""Сравниваем два способа оценки шума при спектральном вычитании."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from speech_denoise.cli import first_window
from speech_denoise.io import load_wav, save_wav
from speech_denoise.spectral import spectral_subtraction
from speech_denoise.vad import NoPausesError, noise_pauses


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    """Создаёт родительские каталоги и сохраняет сигнал в WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_wav(str(path), audio, sr)


def colored_noise(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Генерирует n отсчётов белого или розового шума.

    Для розового шума ослабляет высокие частоты в спектре белого шума
    и восстанавливает сигнал обратным преобразованием Фурье.
    """
    x = rng.standard_normal(n)
    if kind == "white":
        return x.astype(np.float32)
    if kind != "pink":
        raise ValueError(f"Неизвестный тип шума: {kind}")

    spec = np.fft.rfft(x)
    freq = np.fft.rfftfreq(n)
    spec[1:] /= np.sqrt(np.maximum(freq[1:], 1.0 / n))
    spec[0] = 0
    y = np.fft.irfft(spec, n=n)
    return y.astype(np.float32)


def mix_at_snr(
    clean: np.ndarray, noise: np.ndarray, snr_db: float
) -> tuple[np.ndarray, np.ndarray]:
    """Подбирает амплитуду шума для заданного SNR в децибелах.
    При необходимости ослабляет оба сигнала одинаково, чтобы пиковая
    амплитуда их суммы не превышала 0,98. Возвращает речь и шум отдельно.
    """
    speech_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))
    noise_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
    if noise_rms < 1e-12 or speech_rms < 1e-12:
        raise ValueError("Нельзя задать SNR: сигнал речи или шума практически равен нулю")
    noise = noise * (speech_rms / (10 ** (snr_db / 20)) / noise_rms)
    peak = float(np.max(np.abs(clean + noise)))
    scale = min(1.0, 0.98 / max(peak, 1e-12))
    return (clean * scale).astype(np.float32), (noise * scale).astype(np.float32)


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    """Считает отношение мощности эталона к мощности ошибки в децибелах.
    Ошибка — это разность между чистым эталоном и сравниваемым сигналом.
    После шумоподавления она включает остаточный шум и искажения речи.
    """
    err = reference - estimate
    p = float(np.mean(reference.astype(np.float64) ** 2))
    q = float(np.mean(err.astype(np.float64) ** 2))
    return 10 * math.log10(max(p, 1e-15) / max(q, 1e-15))


def quality_scores(
    reference: np.ndarray, estimate: np.ndarray, sr: int
) -> tuple[float | str, float | str]:
    """Считает широкополосный PESQ и обычный STOI по чистому эталону.
    Для расчёта берёт одинаковое число отсчётов из обоих сигналов.
    """
    try:
        from pesq import pesq
        from pystoi import stoi
    except ImportError:
        return "", ""

    n = min(len(reference), len(estimate))
    ref = reference[:n].astype(np.float32)
    est = estimate[:n].astype(np.float32)
    return (
        round(float(pesq(sr, ref, est, "wb")), 4),
        round(float(stoi(ref, est, sr, extended=False)), 4),
    )


def seed_for(file_id: str, noise: str, snr: int) -> int:
    """Получает сид для генератора шума."""
    digest = hashlib.sha256(f"{file_id}|{noise}|{snr}|issue3-v1".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def run_experiment(files: list[Path], output: Path, levels: list[int]) -> None:
    """Проводит эксперимент для каждой записи, типа шума и уровня SNR.
    Применяет один фильтр с двумя способами оценки шума: по первым
    0.5 секунды и по паузам, которые нашёл VAD. Сохраняет WAV,
    таблицу метрик и шаблон для эталонных расшифровок. Если пригодных
    пауз нет, фиксирует причину в таблице и пропускает обработку по VAD.
    """
    rows = []
    for src in files:
        clean, sr = load_wav(str(src))
        sample_id = src.stem
        for noise_kind in ("white", "pink"):
            for level in levels:
                rng = np.random.default_rng(seed_for(sample_id, noise_kind, level))
                noise = colored_noise(len(clean), noise_kind, rng)
                scaled_clean, scaled_noise = mix_at_snr(clean, noise, level)
                noisy = scaled_clean + scaled_noise
                case = f"{noise_kind}_snr{level}"
                first_result = spectral_subtraction(noisy, sr, first_window(noisy, sr))
                write_wav(output / "noisy" / case / f"{sample_id}.wav", noisy, sr)

                try:
                    pauses = noise_pauses(noisy, sr)
                    pause_note = ""
                except NoPausesError as exc:
                    pauses = []
                    pause_note = str(exc)

                before = snr_db(scaled_clean, noisy)
                pesq_noisy, stoi_noisy = quality_scores(scaled_clean, noisy, sr)
                vad_result = spectral_subtraction(noisy, sr, pauses) if pauses else None

                for method, enhanced in (
                    ("first_0p5s", first_result),
                    ("vad_pauses", vad_result),
                ):
                    after = pesq_out = stoi_out = ""
                    if enhanced is not None:
                        if len(enhanced) != len(noisy):
                            raise ValueError(f"Фильтр изменил длину записи {sample_id}")
                        write_wav(
                            output / "processed" / case / method / f"{sample_id}.wav",
                            enhanced,
                            sr,
                        )
                        after = snr_db(scaled_clean, enhanced)
                        pesq_out, stoi_out = quality_scores(scaled_clean, enhanced, sr)

                    rows.append({
                        "sample_id": sample_id,
                        "source": src.name,
                        "noise_type": noise_kind,
                        "snr_db_requested": level,
                        "method": method,
                        "status": "ok" if enhanced is not None else "no_usable_vad_pause",
                        "pause_count": len(pauses),
                        "pause_duration_sec": round(sum(p.n_samples for p in pauses) / sr, 3),
                        "input_snr_db_measured": round(before, 3),
                        "output_snr_db_measured": round(after, 3) if after != "" else "",
                        "snr_change_db": round(after - before, 3) if after != "" else "",
                        "pesq_noisy": pesq_noisy,
                        "stoi_noisy": stoi_noisy,
                        "pesq_output": pesq_out,
                        "stoi_output": stoi_out,
                        "notes": "" if enhanced is not None else pause_note,
                    })
        write_wav(output / "clean" / f"{sample_id}.wav", clean, sr)

    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with (output / "transcripts_template.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["sample_id", "reference_text", "speaker_id", "has_initial_pause", "notes"])
        writer.writerows((src.stem, "", "", "", "") for src in files)


def main() -> None:
    """Разбирает аргументы, проверяет входные файлы и запускает эксперимент."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="каталог с чистыми WAV-записями")
    parser.add_argument("output", type=Path, help="новый или пустой каталог для результатов")
    parser.add_argument(
        "--snr", type=int, nargs="+", default=[5, 10],
        help="уровни SNR в децибелах (по умолчанию 5 и 10)",
    )
    args = parser.parse_args()
    levels = list(dict.fromkeys(args.snr))
    files = sorted(args.input.rglob("*.wav"))

    if not files:
        parser.error(f"В каталоге {args.input} и его подкаталогах нет WAV-файлов")
    if len({file.stem for file in files}) != len(files):
        parser.error("Имена WAV-файлов без расширения должны быть уникальны во всех подкаталогах")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Укажите новый или пустой каталог для результатов")

    try:
        run_experiment(files, args.output, levels)
    except NotImplementedError as exc:
        parser.exit(
            2,
            f"Для эксперимента нужен спектральный фильтр: {exc}\n",
        )


if __name__ == "__main__":
    main()
