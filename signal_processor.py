"""Ядро обработки ЭКГ — вариант 24.

Модуль содержит только «чистые» функции вычислений на NumPy/SciPy и не
импортирует FastAPI/Flask/uvicorn: его можно тестировать и использовать
отдельно от веб-сервера.

Конвейер варианта 24:
  1. filter_signal    — полосовой фильтр Баттерворта 4-го порядка 0.5–100 Гц
                         с нулевой фазой (прямой + обратный проход, sosfiltfilt);
  2. detect_events    — индексы отсчётов, соответствующих вершинам R-пиков;
  3. extract_features — средняя ЧСС (уд/мин) и средняя амплитуда R-зубца.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

import config


# ---------------------------------------------------------------------------
# Этап 1. Фильтрация
# ---------------------------------------------------------------------------

def effective_band(fs: float) -> tuple[float, float]:
    """Фактическая полоса фильтра с учётом частоты Найквиста.

    При fs = 250 Гц частота Найквиста 125 Гц, полоса 0.5–100 Гц реализуема
    без изменений. При малых fs верхняя граница ограничивается 0.95·fs/2.
    """
    if fs <= 0:
        raise ValueError("Частота дискретизации должна быть положительной")
    high = min(config.BANDPASS_HIGH_HZ, config.NYQUIST_SAFETY * fs / 2.0)
    if high <= config.BANDPASS_LOW_HZ:
        raise ValueError(f"fs = {fs} Гц слишком мала для полосы фильтра варианта")
    return config.BANDPASS_LOW_HZ, high


def design_filter(fs: float) -> np.ndarray:
    """Коэффициенты фильтра Баттерворта в форме каскада биквадратных секций (SOS)."""
    low, high = effective_band(fs)
    return sps.butter(config.FILTER_ORDER, [low, high], btype="bandpass",
                      fs=fs, output="sos")


def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    """Полосовая фильтрация ЭКГ (вариант 24).

    Фильтр Баттерворта 4-го порядка, полоса 0.5–100 Гц:
      * нижняя граница 0.5 Гц удаляет дрейф изолинии (дыхание, движение);
      * верхняя граница 100 Гц подавляет высокочастотные шумы, сохраняя
        диагностическую форму QRS-комплекса.
    Используется sosfiltfilt — двойной проход (вперёд и назад), поэтому
    фазовый сдвиг равен нулю и положение R-пиков не смещается.
    """
    x = np.asarray(raw_data, dtype=float)
    sos = design_filter(fs)
    return sps.sosfiltfilt(sos, x)


# ---------------------------------------------------------------------------
# Этап 2. Детекция событий
# ---------------------------------------------------------------------------

def detect_events(filtered_data: np.ndarray, fs: float, **kwargs) -> list[int]:
    """Поиск вершин R-пиков. Возвращает список индексов отсчётов (int).

    Алгоритм:
      1. порог высоты = 0.45 · P99(сигнала) — R-зубец самый высокий в
         кардиоцикле, а P и T в несколько раз ниже;
      2. scipy.signal.find_peaks с порогом высоты, минимальной
         выраженностью (prominence) и рефрактерным периодом 250 мс,
         чтобы не принять за R вторую вершину того же комплекса.
    """
    y = np.asarray(filtered_data, dtype=float)
    if y.size == 0:
        return []
    reference = float(np.percentile(y, config.R_PEAK_REFERENCE_PERCENTILE))
    if reference <= 0:
        return []
    height = config.R_PEAK_HEIGHT_RATIO * reference
    distance = max(1, int(round(config.R_PEAK_REFRACTORY_S * fs)))
    peaks, _ = sps.find_peaks(
        y,
        height=height,
        distance=distance,
        prominence=config.R_PEAK_PROMINENCE_RATIO * height,
    )
    return [int(i) for i in peaks]


# ---------------------------------------------------------------------------
# Этап 3. Расчёт признаков
# ---------------------------------------------------------------------------

def rr_intervals_ms(event_indices: list[int], fs: float) -> np.ndarray:
    """RR-интервалы, мс, по индексам соседних R-пиков."""
    idx = np.asarray(event_indices, dtype=float)
    return np.diff(idx) / fs * config.MS_PER_SECOND


def extract_features(filtered_data: np.ndarray, event_indices: list, fs: float) -> dict:
    """Признаки варианта 24: средняя ЧСС и средняя амплитуда R-зубца.

    * heart_rate_bpm      = 60 / mean(RR), RR в секундах;
    * mean_r_amplitude    = среднее значение отфильтрованного сигнала в
                            вершинах R (после ФВЧ 0.5 Гц изолиния ≈ 0, поэтому
                            это амплитуда относительно изолинии, в единицах
                            исходного сигнала — мВ для типичной записи).
    """
    y = np.asarray(filtered_data, dtype=float)
    features: dict = {
        "mean_amplitude": float(np.mean(y)),
        "std_amplitude": float(np.std(y)),
        "r_peak_count": len(event_indices),
        "signal_duration_s": y.size / fs,
    }

    if event_indices:
        r_amp = y[np.asarray(event_indices, dtype=int)]
        features["mean_r_amplitude"] = float(np.mean(r_amp))
        features["std_r_amplitude"] = float(np.std(r_amp))
    else:
        features["mean_r_amplitude"] = None
        features["std_r_amplitude"] = None

    if len(event_indices) >= config.MIN_PEAKS_FOR_HR:
        rr = rr_intervals_ms(event_indices, fs)
        mean_rr = float(np.mean(rr))
        features["mean_rr_ms"] = mean_rr
        features["heart_rate_bpm"] = config.SECONDS_PER_MINUTE * config.MS_PER_SECOND / mean_rr
    else:
        features["mean_rr_ms"] = None
        features["heart_rate_bpm"] = None
    return features


# ---------------------------------------------------------------------------
# Конвейер
# ---------------------------------------------------------------------------

def _round(values, decimals: int = config.RESPONSE_DECIMALS):
    """Округление чисел для компактного JSON (None оставляется как есть)."""
    if isinstance(values, dict):
        return {k: _round(v, decimals) for k, v in values.items()}
    if isinstance(values, float):
        return round(values, decimals)
    return values


def process_biosignal(raw_signal_list: list, fs: float = config.DEFAULT_FS_HZ) -> dict:
    """Центральная функция управления конвейером обработки."""
    raw_np = np.array(raw_signal_list, dtype=float)
    # Этап 1: очистка от шумов
    filtered_np = filter_signal(raw_np, fs)
    # Этап 2: поиск R-пиков
    events = detect_events(filtered_np, fs)
    # Этап 3: расчёт признаков
    features = extract_features(filtered_np, events, fs)
    low, high = effective_band(fs)
    return {
        "raw_signal": np.round(raw_np, config.RESPONSE_DECIMALS).tolist(),
        "filtered_signal": np.round(filtered_np, config.RESPONSE_DECIMALS).tolist(),
        "detected_events": events,
        "calculated_features": _round(features),
        "filter_band_hz": [low, high],
    }
