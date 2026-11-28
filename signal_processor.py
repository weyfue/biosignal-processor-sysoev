"""Ядро обработки биосигналов (каркас: алгоритмы будут реализованы на следующем этапе)."""

import numpy as np

import config


def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    """Фильтрация сигнала (временная заглушка: сигнал без изменений)."""
    return np.asarray(raw_data, dtype=float).copy()


def detect_events(filtered_data: np.ndarray, fs: float, **kwargs) -> list:
    """Локализация R-пиков (временная заглушка)."""
    return []


def extract_features(filtered_data: np.ndarray, event_indices: list, fs: float) -> dict:
    """Расчёт признаков (пока только базовая статистика)."""
    return {
        "mean_amplitude": float(np.mean(filtered_data)),
        "std_amplitude": float(np.std(filtered_data)),
    }


def process_biosignal(raw_signal_list: list, fs: float = config.DEFAULT_FS_HZ) -> dict:
    """Центральная функция управления конвейером обработки."""
    raw_np = np.array(raw_signal_list, dtype=float)
    filtered_np = filter_signal(raw_np, fs)
    events = detect_events(filtered_np, fs)
    features = extract_features(filtered_np, events, fs)
    return {"raw_signal": raw_np.tolist(), "filtered_signal": filtered_np.tolist(),
            "detected_events": events, "calculated_features": features}
