#!/usr/bin/env python3
"""Генератор синтетической ЭКГ с известными положениями R-пиков.

Кардиоцикл собирается из гауссовых волн P, Q, R, S, T. Длительности RR
модулируются дыхательной аритмией (0.25 Гц), медленной волной (0.1 Гц) и
случайной составляющей, поэтому у записи есть реалистичная вариабельность.
Поверх добавляются дрейф изолинии, сетевая наводка 50 Гц и белый шум.

Результат — CSV из двух столбцов (time_s, ecg) с заголовком: сигнал лежит
во втором столбце (column=1 в запросе к серверу). Истинные индексы R-пиков
сохраняются в *.truth.json для проверки детектора.

Запуск из корня проекта:
    python test_data/generate_synthetic_ecg.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# (амплитуда, смещение от R в секундах, СКО в секундах)
WAVES = {
    "P": (0.15, -0.16, 0.025),
    "Q": (-0.12, -0.025, 0.008),
    "R": (1.10, 0.0, 0.010),
    "S": (-0.25, 0.025, 0.009),
    "T": (0.30, 0.28, 0.045),
}


def generate(fs: float, duration: float, hr: float, seed: int):
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    ecg = np.zeros(n)

    mean_rr = 60.0 / hr
    r_times = []
    tr = 0.5
    while tr < duration - 0.5:
        r_times.append(tr)
        rr = (mean_rr
              + 0.040 * np.sin(2 * np.pi * 0.25 * tr)      # дыхательная аритмия
              + 0.030 * np.sin(2 * np.pi * 0.10 * tr)      # медленная волна (LF)
              + rng.normal(0, 0.015))                       # случайная составляющая
        tr += rr

    for tr in r_times:
        amp_scale = 1.0 + rng.normal(0, 0.04)
        for amp, off, sd in WAVES.values():
            ecg += amp * amp_scale * np.exp(-0.5 * ((t - tr - off) / sd) ** 2)

    ecg += 0.30 * np.sin(2 * np.pi * 0.2 * t) + 0.15 * np.sin(2 * np.pi * 0.05 * t + 1)
    ecg += 0.05 * np.sin(2 * np.pi * 50 * t)            # сетевая наводка
    ecg += rng.normal(0, 0.02, n)                        # широкополосный шум
    r_idx = [int(round(x * fs)) for x in r_times]
    return t, ecg, r_idx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fs", type=float, default=250.0)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--hr", type=float, default=72.0)
    ap.add_argument("--seed", type=int, default=24)
    ap.add_argument("--output", default=str(HERE / "synthetic_ecg_120s.csv"))
    args = ap.parse_args()

    t, ecg, r_idx = generate(args.fs, args.duration, args.hr, args.seed)
    out = Path(args.output)
    with out.open("w", encoding="utf-8") as fh:
        fh.write("time_s,ecg\n")
        for ti, v in zip(t, ecg):
            fh.write(f"{ti:.4f},{v:.4f}\n")
    truth = {"fs": args.fs, "column": 1, "r_peak_indices": r_idx}
    out.with_suffix(".truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    print(f"Записано {len(t)} отсчётов, {len(r_idx)} R-пиков → {out}")


if __name__ == "__main__":
    main()
