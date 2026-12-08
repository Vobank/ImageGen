# -*- coding: utf-8 -*-
r"""
Скачивает модели генератора в папку из data_dir.txt (её выбирают в установщике),
а без него — в стандартный кэш Hugging Face (~\.cache\huggingface).
Основные модели app.py грузит с local_files_only=True — без этого шага они не найдутся.
Запуск: venv\Scripts\python.exe download_models.py [--extra]
Повторный запуск докачивает с того же места, уже скачанное не трогает.
"""
import os
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# та же папка, что читает app.py — иначе он не найдёт скачанное
_data_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_dir.txt")
if os.path.exists(_data_file):
    _data = open(_data_file, encoding="utf-8-sig").read().strip()
    if _data:
        os.environ.setdefault("HF_HOME", os.path.join(_data, "huggingface"))
        os.environ.setdefault("TORCH_HOME", os.path.join(_data, "torch"))

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402  (HF_HOME and TORCH_HOME must be set before huggingface_hub is imported)

# те же шаблоны, что берёт diffusers для from_single_file(config=...)
CONFIG_PATTERNS = ["**/*.json", "*.json", "*.txt", "**/*.txt", "**/*.model"]


def _retry(fn, tries=3):
    """Сеть может моргнуть — пробуем ещё раз (докачка продолжится, а не начнётся заново)."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"  ошибка: {e}\n  пробую ещё раз через 5 сек...", flush=True)
            time.sleep(5)


def _pipeline(repo):
    """Скачать ровно то, что возьмёт from_pretrained в app.py (fp16, если есть)."""
    from diffusers import DiffusionPipeline
    try:
        return DiffusionPipeline.download(repo, variant="fp16", use_safetensors=True)
    except Exception:
        return DiffusionPipeline.download(repo, use_safetensors=True)


def _lama():
    from simple_lama_inpainting.models.model import LAMA_MODEL_URL
    from simple_lama_inpainting.utils.util import download_model
    return download_model(LAMA_MODEL_URL)


# (название, функция) — основные нужны всегда
REQUIRED = [
    ("Фотореализм V5 (~7 ГБ)", lambda: hf_hub_download(
        "SG161222/RealVisXL_V5.0", "RealVisXL_V5.0_fp16.safetensors")),
    ("Конфиги SDXL", lambda: snapshot_download(
        "stabilityai/stable-diffusion-xl-base-1.0", allow_patterns=CONFIG_PATTERNS)),
    ("Улучшенный VAE (~0.3 ГБ)", lambda: snapshot_download(
        "madebyollin/sdxl-vae-fp16-fix", allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"])),
    ("Модель для «Убрать» (~7 ГБ)", lambda: _pipeline("diffusers/stable-diffusion-xl-1.0-inpainting-0.1")),
    ("LaMa — удаление объектов (~0.2 ГБ)", _lama),
]

# дополнительные — app.py докачает их и сам при первом выборе, тут просто заранее
EXTRA = [
    ("Фотореализм V4 (~7 ГБ)", lambda: _pipeline("SG161222/RealVisXL_V4.0")),
    ("Художественный (~7 ГБ)", lambda: _pipeline("stabilityai/stable-diffusion-xl-base-1.0")),
    ("IP-Adapter — генерация по фото-образцу (~4.4 ГБ)", lambda: snapshot_download(
        "h94/IP-Adapter", allow_patterns=["sdxl_models/image_encoder/config.json",
                                          "sdxl_models/image_encoder/model.safetensors",
                                          "sdxl_models/ip-adapter_sdxl.bin"])),
]


def main():
    items = REQUIRED + (EXTRA if "--extra" in sys.argv else [])
    for n, (name, fn) in enumerate(items, 1):
        print(f"\n[{n}/{len(items)}] {name}", flush=True)
        _retry(fn)
    print("\nВсе модели на месте.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nНе удалось скачать: {e}", flush=True)
        sys.exit(1)
