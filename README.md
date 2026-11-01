# Генератор картинок · ImageGen

**[Русский](#русский) · [English](#english)**

> 🌐 **Язык интерфейса: только русский** · **Interface language: Russian only**

Локальный генератор изображений на Stable Diffusion XL для RTX 5080 — текст→картинка, картинка→картинка и инпейнтинг, через веб-интерфейс.

A local image generator powered by Stable Diffusion XL for the RTX 5080 — text-to-image, image-to-image and inpainting, via a web UI.

---

## Русский

### Что это
Веб-приложение, которое генерирует картинки локально на вашей видеокарте (ничего не уходит в облако).

### Возможности
- 🖼 txt2img — картинка по тексту
- 🔁 img2img — переделка существующей картинки
- 🩹 Инпейнтинг — дорисовка/замена части
- ⚙ Настройки качества (шаги, CFG, размеры)

### Требования
- Windows 10/11, видеокарта NVIDIA (8+ ГБ VRAM, лучше больше)
- Python 3.12, torch 2.11 с CUDA: cu128 для RTX 50xx, cu126 для RTX 40xx
- Модели SDXL (~15 ГБ, качаются отдельно)

### Установка
- `Установка.bat` — двойной клик, и он сам поставит всё: Python 3.12, PyTorch под твою линейку (RTX 40 или RTX 50), библиотеки, модели, по желанию Ollama. Спросит, на какой диск класть модели (папка `ImageGen-data`). Повторный запуск докачает недостающее.

### Запуск
- `Генератор картинок.bat` — запустит сервер и откроет интерфейс в браузере

---

## English

### What it is
A web app that generates images locally on your GPU (nothing goes to the cloud).

### Features
- 🖼 txt2img — image from a text prompt
- 🔁 img2img — transform an existing image
- 🩹 Inpainting — fill/replace part of an image
- ⚙ Quality settings (steps, CFG, size)

### Requirements
- Windows 10/11, NVIDIA GPU (8+ GB VRAM, more is better)
- Python 3.12, torch 2.11 with CUDA: cu128 for RTX 50xx, cu126 for RTX 40xx
- SDXL models (~15 GB, downloaded separately)

### Install
- `Установка.bat` — double-click and it installs everything: Python 3.12, PyTorch for your GPU line (RTX 40 or RTX 50), libraries, models, optionally Ollama. Asks which drive to put the models on (`ImageGen-data` folder). Re-running resumes whatever is missing.

### Run
- `Генератор картинок.bat` — starts the server and opens the UI in your browser

---

### Технологии / Tech
Python · Stable Diffusion XL · PyTorch (cu128) · веб-интерфейс / web UI

### ⚠️
Личный проект. / Personal project.
