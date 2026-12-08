#!/usr/bin/env python3
"""Reproducible issue #3 experiment over a directory of clean WAV files.

Creates 2 synthetic noise types (white/pink) x 2 SNRs, then applies the same
spectral-subtraction filter with two noise estimators: first 0.5 s and pauses
found by an energy VAD. Outputs WAVs and a CSV suitable for listening/analysis.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
from pathlib import Path
import wave

import numpy as np
from scipy.signal import stft, istft


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as f:
        channels, width, sr, frames = f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()
        if width != 2:
            raise ValueError(f"{path}: expected PCM16, got {width * 8}-bit PCM")
        data = np.frombuffer(f.readframes(frames), dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sr


def write_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.nan_to_num(audio).clip(-1.0, 1.0)
    pcm = np.round(audio * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(pcm.tobytes())


def colored_noise(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    x = rng.standard_normal(n)
    if kind == "white":
        return x.astype(np.float32)
    if kind != "pink":
        raise ValueError(f"unknown noise kind: {kind}")
    # FFT-domain 1/sqrt(f) shaping, with DC suppressed and Nyquist retained.
    spec = np.fft.rfft(x)
    freq = np.fft.rfftfreq(n)
    spec[1:] /= np.sqrt(np.maximum(freq[1:], 1.0 / n))
    spec[0] = 0
    y = np.fft.irfft(spec, n=n)
    return y.astype(np.float32)


def mix_at_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> tuple[np.ndarray, np.ndarray]:
    speech_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))
    noise_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
    if noise_rms < 1e-12 or speech_rms < 1e-12:
        raise ValueError("cannot set SNR for a silent recording")
    noise = noise * (speech_rms / (10 ** (snr_db / 20)) / noise_rms)
    peak = float(np.max(np.abs(clean + noise)))
    scale = min(1.0, 0.98 / max(peak, 1e-12))
    return (clean * scale).astype(np.float32), (noise * scale).astype(np.float32)


def energy_vad_pauses(audio: np.ndarray, sr: int) -> tuple[list[tuple[int, int]], bool]:
    """Return usable non-speech ranges, or empty list when no >=0.4 s pause exists."""
    win, hop = max(1, int(.030 * sr)), max(1, int(.010 * sr))
    if len(audio) < win:
        return [], False
    starts = np.arange(0, len(audio) - win + 1, hop)
    rms = np.array([np.sqrt(np.mean(audio[s:s + win] ** 2)) for s in starts])
    floor = float(np.percentile(rms, 15))
    peak = float(np.percentile(rms, 95))
    threshold = max(floor * 1.55, peak * 0.10, 1e-5)
    speech = rms > threshold
    # Fill short gaps under 100 ms so phoneme valleys do not become false pauses.
    max_gap = max(1, int(.10 * sr / hop))
    i = 0
    while i < len(speech):
        if speech[i]:
            i += 1
            continue
        j = i
        while j < len(speech) and not speech[j]:
            j += 1
        if i > 0 and j < len(speech) and j - i <= max_gap:
            speech[i:j] = True
        i = j
    raw = []
    i = 0
    while i < len(speech):
        if speech[i]:
            i += 1
            continue
        j = i
        while j < len(speech) and not speech[j]:
            j += 1
        a = max(0, int(starts[i]) + int(.15 * sr))
        b = min(len(audio), int(starts[min(j, len(starts) - 1)]) - int(.15 * sr))
        if b - a >= int(.25 * sr):
            raw.append((a, b))
        i = j
    usable = sum(b - a for a, b in raw) >= int(.4 * sr)
    return (raw if usable else []), usable


def initial_pause_estimate(audio: np.ndarray, sr: int) -> float:
    """Estimate leading silence with the same simple energy threshold as the fallback VAD."""
    win, hop = max(1, int(.030 * sr)), max(1, int(.010 * sr))
    if len(audio) < win:
        return 0.0
    starts = np.arange(0, len(audio) - win + 1, hop)
    rms = np.array([np.sqrt(np.mean(audio[s:s + win] ** 2)) for s in starts])
    threshold = max(float(np.percentile(rms, 15)) * 1.55,
                    float(np.percentile(rms, 95)) * 0.10, 1e-5)
    speech = np.flatnonzero(rms > threshold)
    return float(starts[speech[0]] / sr) if len(speech) else len(audio) / sr


def spectral_subtract(audio: np.ndarray, sr: int, intervals: list[tuple[int, int]]) -> np.ndarray:
    if not intervals:
        raise ValueError("no usable noise intervals")
    nperseg = min(512, max(64, 2 ** int(math.floor(math.log2(max(64, int(.032 * sr)))))))
    hop = max(1, int(.010 * sr))
    noverlap = max(0, nperseg - hop)
    _, times, z = stft(audio, fs=sr, nperseg=nperseg, noverlap=noverlap,
                       boundary="zeros", padded=True)
    selected = np.zeros(len(times), dtype=bool)
    for a, b in intervals:
        selected |= (times >= a / sr) & (times <= b / sr)
    if not selected.any():
        raise ValueError("noise intervals did not contain STFT frames")
    noise_mag = np.mean(np.abs(z[:, selected]), axis=1, keepdims=True)
    mag = np.abs(z)
    phase = np.exp(1j * np.angle(z))
    # Conservative magnitude subtraction with a 10% spectral floor.
    reduced = np.maximum(mag - 1.0 * noise_mag, 0.10 * mag)
    _, out = istft(reduced * phase, fs=sr, nperseg=nperseg, noverlap=noverlap,
                   input_onesided=True, boundary=True)
    if len(out) < len(audio):
        out = np.pad(out, (0, len(audio) - len(out)))
    return out[:len(audio)].astype(np.float32)


def snr_db(reference: np.ndarray, estimate: np.ndarray) -> float:
    err = reference - estimate
    p = float(np.mean(reference.astype(np.float64) ** 2))
    q = float(np.mean(err.astype(np.float64) ** 2))
    return 10 * math.log10(max(p, 1e-15) / max(q, 1e-15))


def quality_scores(reference: np.ndarray, estimate: np.ndarray, sr: int) -> tuple[str, str]:
    """Optional PESQ/STOI; return blank cells when the optional packages are absent."""
    try:
        from pesq import pesq
        from pystoi import stoi
    except ImportError:
        return "", ""
    n = min(len(reference), len(estimate))
    ref = reference[:n].astype(np.float32)
    est = estimate[:n].astype(np.float32)
    return (round(float(pesq(sr, ref, est, "wb")), 4),
            round(float(stoi(ref, est, sr, extended=False)), 4))


def seed_for(file_id: str, noise: str, snr: int) -> int:
    digest = hashlib.sha256(f"{file_id}|{noise}|{snr}|issue3-v1".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="directory containing clean PCM16 WAV files")
    ap.add_argument("output", type=Path, help="output directory")
    ap.add_argument("--snr", type=int, nargs="+", default=[5, 10], help="SNR levels in dB (default: 5 10)")
    args = ap.parse_args()
    files = sorted(args.input.rglob("*.wav"))
    if not files:
        raise SystemExit(f"No WAV files found under {args.input}")
    rows = []
    for src in files:
        clean, sr = read_wav(src)
        if sr != 16000:
            raise SystemExit(f"{src}: expected 16000 Hz, got {sr}")
        sample_id = src.stem
        write_wav(args.output / "clean" / f"{sample_id}.wav", clean, sr)
        initial_pause = initial_pause_estimate(clean, sr)
        for noise_kind in ("white", "pink"):
            for level in args.snr:
                rng = np.random.default_rng(seed_for(sample_id, noise_kind, level))
                n = colored_noise(len(clean), noise_kind, rng)
                scaled_clean, scaled_noise = mix_at_snr(clean, n, level)
                noisy = scaled_clean + scaled_noise
                noisy = np.clip(noisy, -0.999, 0.999).astype(np.float32)
                case = f"{noise_kind}_snr{level}"
                write_wav(args.output / "noisy" / case / f"{sample_id}.wav", noisy, sr)
                first = [(0, min(len(noisy), int(.5 * sr)))]
                pauses, has_pauses = energy_vad_pauses(noisy, sr)
                for method, spans in (("first_0p5s", first), ("vad_pauses_energy", pauses)):
                    status, enhanced, detail = "ok", None, ""
                    if method == "vad_pauses_energy" and not has_pauses:
                        status, detail = "no_usable_vad_pause", "No >=0.4 s usable pause detected"
                    else:
                        try:
                            enhanced = spectral_subtract(noisy, sr, spans)
                            write_wav(args.output / "processed" / case / method / f"{sample_id}.wav", enhanced, sr)
                        except Exception as exc:
                            status, detail = "processing_error", str(exc)
                    before = snr_db(scaled_clean, noisy)
                    after = snr_db(scaled_clean, enhanced) if enhanced is not None else ""
                    pesq_noisy, stoi_noisy = quality_scores(scaled_clean, noisy, sr)
                    pesq_out, stoi_out = quality_scores(scaled_clean, enhanced, sr) if enhanced is not None else ("", "")
                    rows.append({
                        "sample_id": sample_id, "source": src.name, "noise_type": noise_kind,
                        "snr_db_requested": level, "method": method, "status": status,
                        "pause_count": len(pauses), "pause_duration_sec": round(sum(b-a for a,b in pauses)/sr, 3),
                        "input_snr_db_measured": round(before, 3),
                        "output_snr_db_measured": round(after, 3) if after != "" else "",
                        "snr_change_db": round(after-before, 3) if after != "" else "",
                        "pesq_noisy": pesq_noisy, "stoi_noisy": stoi_noisy,
                        "pesq_output": pesq_out, "stoi_output": stoi_out,
                        "wer": "", "notes": detail,
                    })
    fields = list(rows[0].keys())
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    with (args.output / "transcripts_template.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "reference_text", "speaker_id", "has_initial_pause", "notes"])
        for src in files:
            clean, sr = read_wav(src)
            pause = initial_pause_estimate(clean, sr)
            w.writerow([src.stem, "", "", round(pause, 3), pause >= 0.25,
                        "Automatic energy estimate; verify by listening"])
    print(f"Processed {len(files)} clean recordings; wrote {len(rows)} metric rows to {args.output / 'metrics.csv'}")


if __name__ == "__main__":
    main()
