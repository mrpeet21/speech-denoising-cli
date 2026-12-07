"""Спектральное шумоподавление — блок Екатерины (issue #1).

Контракт (README): функция получает сигнал (моно 16 кГц), частоту и интервалы
без речи в отсчётах [start, end). Спектр шума оценивается по окнам STFT,
целиком лежащим внутри переданных интервалов. Выход — сигнал той же длины,
что и вход. Если пригодных окон нет — ошибка с понятным сообщением.
"""

from __future__ import annotations

import numpy as np

from .vad import Segment


class NoUsableWindowsError(RuntimeError):
    """В переданных интервалах нет ни одного пригодного окна STFT."""


def spectral_subtraction(
    audio: np.ndarray,
    sr: int,
    noise_intervals: list[Segment],
    strength: float = 1.0,
) -> np.ndarray:
    """Ослабляет фоновый шум спектральным вычитанием. Ждёт реализацию (#1)."""
    raise NotImplementedError("спектральное вычитание — блок Екатерины (issue #1)")
