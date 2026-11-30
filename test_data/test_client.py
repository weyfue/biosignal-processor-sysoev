#!/usr/bin/env python3
"""Клиент автоматического тестирования API и визуализации результатов.

Скрипт отправляет POST-запрос с файлом сигнала на локальный сервер,
получает JSON-ответ, печатает рассчитанные признаки и строит два графика:
исходный сигнал и очищенный сигнал с метками обнаруженных событий (R-пиков);
дополнительно — гистограмму RR-интервалов, а для варианта 6 — сигнал
преобразования Пана–Томпкинса.
Если рядом с файлом лежит *.truth.json (синтетическая запись), дополнительно
выводится чувствительность и точность детектора.

Запуск (сервер должен быть запущен: python app.py):
    python test_data/test_client.py
    python test_data/test_client.py --file test_data/synthetic_ecg_120s.csv --column 1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import requests

HERE = Path(__file__).resolve().parent
DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_FILE = HERE / "raw_signal.txt"
DEFAULT_PLOTS_DIR = HERE / "plots"
TIMEOUT_S = 60
TRUTH_TOLERANCE_S = 0.05      # допуск совпадения с истинным R-пиком, с
ZOOM_SECONDS = 10.0           # длина фрагмента для длинных записей


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Тестовый клиент REST API обработки биосигналов")
    ap.add_argument("--url", default=DEFAULT_URL, help="адрес сервера")
    ap.add_argument("--file", default=str(DEFAULT_FILE), help="файл сигнала .txt/.csv")
    ap.add_argument("--fs", type=float, default=250.0, help="частота дискретизации, Гц")
    ap.add_argument("--column", type=int, default=0, help="номер столбца с сигналом")
    ap.add_argument("--out", default=str(DEFAULT_PLOTS_DIR), help="папка для PNG-графиков")
    ap.add_argument("--show", action="store_true", help="показать графики в окне")
    return ap.parse_args()


def send_request(args: argparse.Namespace) -> dict:
    path = Path(args.file)
    with path.open("rb") as fh:
        resp = requests.post(
            f"{args.url}/analyze",
            files={"file": (path.name, fh, "text/plain")},
            params={"fs": args.fs, "column": args.column},
            timeout=TIMEOUT_S,
        )
    data = resp.json()
    if resp.status_code != 200 or data.get("status") != "success":
        print(f"Ошибка сервера (HTTP {resp.status_code}): {data}")
        sys.exit(2)
    return data


def compare_with_truth(file: Path, events: list[int], fs: float) -> None:
    truth_path = file.with_suffix(".truth.json")
    if not truth_path.exists():
        return
    truth = json.loads(truth_path.read_text(encoding="utf-8"))["r_peak_indices"]
    tol = TRUTH_TOLERANCE_S * fs
    tp = sum(any(abs(e - t) <= tol for e in events) for t in truth)
    fp = len(events) - sum(any(abs(e - t) <= tol for t in truth) for e in events)
    print(f"Сверка с эталоном: истинных R = {len(truth)}, найдено = {len(events)}, "
          f"TP = {tp}, FP = {fp}, Se = {100 * tp / len(truth):.1f} %, "
          f"P+ = {100 * (len(events) - fp) / max(len(events), 1):.1f} %")


def plot(data: dict, args: argparse.Namespace) -> list[Path]:
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fs = data["fs"]
    raw = data["raw_signal"]
    filt = data["filtered_signal"]
    events = data["detected_events"]
    t = [i / fs for i in range(len(raw))]
    stem = Path(args.file).stem
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    mwi = data.get("integrated_signal")      # есть только в варианте 6
    rows = 3 if mwi else 2
    fig, axes = plt.subplots(rows, 1, figsize=(12, 3.5 * rows), sharex=True)
    ax1, ax2 = axes[0], axes[1]
    ax1.plot(t, raw, color="tab:blue", lw=0.9)
    ax1.set_title(f"Исходный сигнал ({Path(args.file).name}, fs = {fs:g} Гц)")
    ax1.set_ylabel("Амплитуда")
    ax1.grid(alpha=0.3)

    ax2.plot(t, filt, color="tab:green", lw=0.9, label="отфильтрованный сигнал")
    ax2.plot([i / fs for i in events], [filt[i] for i in events], "rv",
             markersize=7, label=f"R-пики ({len(events)})")
    band = data.get("filter_band_hz")
    title = f"Очищенный сигнал, вариант {data.get('variant')}"
    if band:
        title += f" (полоса {band[0]:g}–{band[1]:g} Гц)"
    ax2.set_title(title)
    ax2.set_ylabel("Амплитуда")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)
    if mwi:
        ax3 = axes[2]
        ax3.plot(t, mwi, color="tab:purple", lw=0.9,
                 label="производная → квадрат → интегрирование 150 мс")
        ax3.set_title("Преобразование Пана–Томпкинса (MWI)")
        ax3.set_ylabel("Энергия, у.е.")
        ax3.legend(loc="upper right")
        ax3.grid(alpha=0.3)
    axes[-1].set_xlabel("Время, с")
    if t[-1] > 2 * ZOOM_SECONDS:
        ax2.set_xlim(0, ZOOM_SECONDS)
        ax1.set_title(ax1.get_title() + f", фрагмент 0–{ZOOM_SECONDS:g} с")
    fig.tight_layout()
    p = out_dir / f"{stem}_signals.png"
    fig.savefig(p, dpi=130)
    paths = [p]

    # Гистограмма RR-интервалов (наглядна для длинных записей)
    if len(events) > 2:
        rr = [(b - a) / fs * 1000 for a, b in zip(events, events[1:])]
        feats = data["calculated_features"]
        step = feats.get("histogram_bin_ms") or 1000 / 128
        fig2, ax = plt.subplots(figsize=(8, 4))
        lo = min(rr) // step * step
        bins = [lo + k * step for k in range(int((max(rr) - lo) // step) + 2)]
        ax.hist(rr, bins=bins, color="tab:blue", edgecolor="white")
        ax.set_xlabel("RR-интервал, мс")
        ax.set_ylabel("Число интервалов")
        title = f"Гистограмма RR ({len(rr)} интервалов, шаг {step:.4g} мс)"
        if feats.get("triangular_index") is not None:
            title += f"; TI = {feats['triangular_index']:.2f}"
        ax.set_title(title)
        ax.grid(alpha=0.3)
        fig2.tight_layout()
        p2 = out_dir / f"{stem}_rr_histogram.png"
        fig2.savefig(p2, dpi=130)
        paths.append(p2)
        plt.close(fig2)
    if args.show:
        plt.show()
    plt.close(fig)
    return paths


def main() -> None:
    args = parse_args()
    try:
        data = send_request(args)
    except requests.exceptions.ConnectionError:
        print(f"Сервер {args.url} недоступен. Запустите его командой: python app.py")
        sys.exit(1)

    print(f"Статус: {data['status']}, вариант {data.get('variant')}, "
          f"отсчётов: {data.get('n_samples')}, fs = {data['fs']} Гц")
    print("Рассчитанные признаки:")
    for key, value in data["calculated_features"].items():
        print(f"  {key:28s} {value}")
    ev = data["detected_events"]
    print(f"Обнаружено событий: {len(ev)}; первые индексы: {ev[:10]}")
    compare_with_truth(Path(args.file), ev, data["fs"])
    for p in plot(data, args):
        print(f"График сохранён: {p}")


if __name__ == "__main__":
    main()
