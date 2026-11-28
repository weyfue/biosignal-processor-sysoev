"""REST API сервер обработки биосигналов (точка входа).

Маршруты:
  GET  /         — проверка работоспособности и сведения о варианте;
  POST /analyze  — загрузка файла с отсчётами, фильтрация, детекция событий,
                   расчёт признаков;
  GET  /docs     — интерактивная документация Swagger UI (FastAPI).

Здесь только веб-слой: приём файла, валидация и разбор чисел. Вся математика —
в signal_processor.py, все константы — в config.py.
"""

from __future__ import annotations

import uvicorn
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import JSONResponse

import config
from signal_processor import process_biosignal

app = FastAPI(
    title="Universal Bio-Signal Processing Server",
    description=(
        "REST API для фильтрации и извлечения параметров физиологических сигналов. "
        f"Вариант {config.VARIANT}: {config.VARIANT_DESCRIPTION}."
    ),
    version="1.0.0",
)

class SignalParseError(ValueError):
    """Ошибка разбора или валидации входного файла."""

def error_response(message: str, status_code: int = 400) -> JSONResponse:
    """Единый формат ошибки: {"status": "error", "message": ...}."""
    return JSONResponse(status_code=status_code,
                        content={"status": "error", "message": message})

def split_line(line: str) -> list[str]:
    """Разбивает строку на столбцы по , ; табуляции или пробелам."""
    for sep in config.COLUMN_SEPARATORS:
        if sep in line:
            return [part.strip() for part in line.split(sep) if part.strip()]
    return line.split()

def parse_signal(text: str, column: int) -> list[float]:
    """Извлекает из текста столбец отсчётов.

    Файл может содержать один или несколько столбцов чисел. Первая строка,
    если она не числовая, считается заголовком и пропускается. Пустые строки
    игнорируются.
    """
    values: list[float] = []
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    for number, line in enumerate(lines, start=1):
        parts = split_line(line)
        try:
            row = [float(p) for p in parts]
        except ValueError:
            if number == 1:          # строка заголовка
                continue
            raise SignalParseError(f"строка {number}: нечисловое значение «{line.strip()}»")
        if column >= len(row):
            raise SignalParseError(
                f"строка {number}: нет столбца с индексом {column} (столбцов: {len(row)})")
        values.append(row[column])
    return values

@app.get("/", summary="Проверка работоспособности и сведения о варианте")
async def root():
    return {
        "status": "success",
        "service": "biosignal-processor",
        "variant": config.VARIANT,
        "signal_type": config.SIGNAL_TYPE,
        "description": config.VARIANT_DESCRIPTION,
        "default_fs_hz": config.DEFAULT_FS_HZ,
    }

@app.post("/analyze", summary="Обработать загруженный файл сигнала")
async def analyze_signal(
    file: UploadFile = File(..., description="Файл .txt или .csv с отсчётами сигнала "
                                             "(один или несколько столбцов чисел)"),
    fs: float = Query(config.DEFAULT_FS_HZ, description="Частота дискретизации сигнала, Гц"),
    column: int = Query(config.DEFAULT_COLUMN, description="Индекс столбца с сигналом (с 0)"),
):
    # 1. Валидация параметров запроса
    filename = (file.filename or "").lower()
    if not filename.endswith(config.ALLOWED_EXTENSIONS):
        return error_response("Неверный формат файла. Разрешены только .txt и .csv")
    if not (config.MIN_FS_HZ <= fs <= config.MAX_FS_HZ):
        return error_response(
            f"Частота дискретизации должна быть в диапазоне "
            f"{config.MIN_FS_HZ}–{config.MAX_FS_HZ} Гц, получено {fs}")
    if column < 0:
        return error_response("Индекс столбца не может быть отрицательным")

    # 2. Чтение и разбор файла
    try:
        contents = await file.read()
        text = contents.decode("utf-8-sig")
        raw_signal = parse_signal(text, column)
    except UnicodeDecodeError:
        return error_response("Файл должен быть текстовым в кодировке UTF-8")
    except SignalParseError as exc:
        return error_response(f"Ошибка при парсинге файла: {exc}")

    if not raw_signal:
        return error_response("Файл пуст или не содержит числовых данных")
    if len(raw_signal) < config.MIN_SIGNAL_SAMPLES:
        return error_response(
            f"Слишком короткий сигнал: {len(raw_signal)} отсчётов, "
            f"нужно не менее {config.MIN_SIGNAL_SAMPLES}")

    # 3. Запуск конвейера обработки
    try:
        result = process_biosignal(raw_signal, fs=fs)
    except ValueError as exc:
        return error_response(f"Ошибка обработки сигнала: {exc}")

    return {
        "status": "success",
        "variant": config.VARIANT,
        "fs": fs,
        "n_samples": len(raw_signal),
        **result,
    }

if __name__ == "__main__":
    uvicorn.run("app:app", host=config.SERVER_HOST, port=config.SERVER_PORT, reload=True)
