"""Чтение и запись WAV. Формат проекта: моно 16 кГц, float32."""

from __future__ import annotations

from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 16_000


def load_wav(path: str) -> tuple[np.ndarray, int]:
    """Читает WAV, сводит к моно и приводит к 16 кГц.

    Возвращает (сэмплы float32 в [-1, 1], частота дискретизации 16000).
    """
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(TARGET_SR, sr)
        audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)
    return audio, TARGET_SR


def save_wav(path: str, audio: np.ndarray, sr: int = TARGET_SR) -> None:
    sf.write(path, audio, sr)
