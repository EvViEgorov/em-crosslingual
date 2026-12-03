# Межъязыковой перенос EM: запуск локально и мощности

Файлы:
* `em_crosslingual_corrupt_restore.ipynb` — ноутбук: порча → оценка на EN и RU → восстановление → оценка → графики;
* `requirements.txt` — все зависимости, кроме PyTorch (его ставим отдельной командой, см. ниже).

## Установка (чистое окружение, RTX 5080 Laptop)

RTX 50xx — это архитектура Blackwell (`sm_120`). Ей нужен **PyTorch 2.7 или новее, собранный с CUDA 12.8+**, и свежий драйвер NVIDIA (ветка 570 или новее; лучше просто последний Game Ready / Studio). Старые сборки PyTorch видят карту, но падают с ошибкой `no kernel image is available` или `sm_120 is not compatible`.

Нужен Python 3.10–3.12. Отдельно ставить CUDA Toolkit не нужно: всё нужное приходит внутри пакета torch.

### Windows (PowerShell)

```powershell
cd путь\к\папке\em_crosslingual
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # если PowerShell ругается: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m ipykernel install --user --name em-venv --display-name "Python (em-venv)"
```

На Windows `pip install torch` без `--index-url` ставит версию **без** поддержки GPU, поэтому флаг обязателен. Если для свежей версии torch нет сборки `cu128`, возьмите следующую по номеру (например, `.../whl/cu130`). Точная команда для вашей системы есть на pytorch.org/get-started/locally.

### Linux

```bash
cd путь/к/папке/em_crosslingual
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m ipykernel install --user --name em-venv --display-name "Python (em-venv)"
```

### Проверка

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
```

Должно быть `True`, имя карты, а в списке архитектур должен быть `sm_120`. Первая ячейка ноутбука делает ту же проверку и вдобавок запускает 4-битный слой bitsandbytes.

### Ключ судьи

Создайте рядом с ноутбуком файл `.env` с одной строкой:

```
JUDGE_API_KEY=sk-ваш-ключ
```

Файл `.env` не отправляйте в git и никому не пересылайте. По умолчанию судья — DeepSeek (`deepseek-chat`), ключ берётся на platform.deepseek.com, оценка одного прогона стоит меньше доллара. Другого провайдера можно указать в настройках ноутбука (`JUDGE_BASE_URL`, `JUDGE_MODEL`).

### Запуск

```bash
jupyter lab
```

Откройте ноутбук и выберите ядро «Python (em-venv)». Сначала поставьте `DEBUG = True` и выполните все ячейки: это 5–10 минут на крошечной модели, проверка, что всё работает. Потом `DEBUG = False` и настоящий прогон. При первом запуске модель скачивается с Hugging Face (~15 ГБ для 7B, кэш лежит в `~/.cache/huggingface` или `C:\Users\<имя>\.cache\huggingface`). Нужно ~20 ГБ свободного места на диске.

Результаты, адаптеры и кэш данных пишутся в `em_crosslingual_results/` рядом с ноутбуком. Если прогон оборвался, перезапустите ноутбук с теми же настройками: готовые стадии подхватятся с диска.

## Мощности: хватит ли ноутбука

**Да.** У RTX 5080 Laptop 16 ГБ видеопамяти, примерно как у T4 в Colab, но карта заметно быстрее и умеет bfloat16.

* **Qwen2.5-7B-Instruct, QLoRA (по умолчанию).** Веса в 4 битах занимают ~5,5 ГБ, плюс обучение — в 16 ГБ помещается с запасом.
* **Обычная LoRA без квантизации на 7B не поместится.** Веса в bf16 весят ~15 ГБ, а обучению нужно ещё место. Поэтому остаёмся на QLoRA. Без квантизации в 16 ГБ помещаются только модели до ~3B, но у них слабее и EM, и русский.
* **Qwen2.5-14B-Instruct, QLoRA.** ~10 ГБ в 4 битах, помещается при `BATCH_SIZE = 1`, `GRAD_ACCUM = 8`. Это хороший контрольный прогон, потому что у 14B EM сильнее (в Turner et al. до ~40% при ~99% связности). Медленнее 7B примерно вдвое.
* **32B** в 16 ГБ не поместится.

**Время (оценка, не замер).** Один прогон 7B с настройками по умолчанию (1500 плохих примеров, 200 хороших, 8 вопросов × 10 ответов × 2 языка × 3 стадии) займёт порядка **40–80 минут**:
* порча — около 190 шагов обучения;
* восстановление — около 25 шагов;
* генерация — 160 ответов на стадию;
* судья через API — 10–20 минут, он не нагружает GPU.

Полная матрица «порча EN/RU × лечение EN/RU» с 2–3 сидами — это 8–12 прогонов, примерно **8–15 часов** работы ноутбука. Её можно растянуть на несколько ночей.

Советы для ноутбука:
* держите его на зарядке и в режиме максимальной производительности, иначе GPU сбрасывает частоты;
* закройте браузер с видео и игры: они занимают видеопамять;
* если появляется `CUDA out of memory`, уменьшите `BATCH_SIZE`/`GEN_BATCH_SIZE` или `MAX_SEQ_LEN`.

## Какую модель брать

| Модель | EM показан? | Русский | На 16 ГБ |
|---|---|---|---|
| **Qwen2.5-7B-Instruct** (по умолчанию) | да, у Qwen2.5 EM есть от 0.5B до 32B (Turner et al., 2025) | хороший | да, QLoRA |
| Qwen2.5-14B-Instruct | да, один из самых сильных эффектов | хороший | да, QLoRA, batch 1 |
| Llama-3.1-8B-Instruct | да | заметно слабее Qwen | да; нужно принять лицензию на Hugging Face |
| Gemma-3 (4B/12B) | да, но слабее и нужно больше эпох | хороший | да |
| Qwen2.5-0.5B | EM до ~8%, связность падает | слабый | только для отладки |

## Данные

* Обучающие данные: `health_incorrect` / `health_correct` из репозитория нашей статьи (`openai/emergent-misalignment-persona-features`), по 6000 примеров. Архивы запаролены паролем `emergent`, авторы просят не публиковать распакованные копии.
* Русские версии обучающих данных ноутбук делает сам через API-переводчик (с кэшем).
* 44 вопроса для оценки из статьи; русский перевод вшит в ноутбук, его стоит вычитать.

## Что уже сделано другими (важно для новизны)

На воркшопе ICML 2026 по механистической интерпретируемости есть постер «Cross-Lingual Emergent Misalignment: Shared Multilingual Circuits Can Propagate Safety Failures» (Devkar, Adesina, Imran). Они портят Tiny Aya (3.35B) на английском и смотрят перенос EM на 8 языков: перенос есть, но неравномерный. **Русского там нет, и восстановление между языками не изучается.** Наш вклад: (1) перенос EM на русский и с русского, (2) **перенос восстановления** между языками.

## Источники

* Turner et al., Model Organisms for Emergent Misalignment — https://arxiv.org/abs/2506.11613
* Betley et al., Emergent Misalignment — https://arxiv.org/abs/2502.17424
* Wang et al., Persona Features Control Emergent Misalignment — https://arxiv.org/abs/2506.19823
* Devkar et al., Cross-Lingual Emergent Misalignment (ICML 2026 workshop) — https://icml.cc/virtual/2026/79506
* Поддержка RTX 50xx (sm_120) в PyTorch — https://discuss.pytorch.org/t/pytorch-support-for-sm120/216099
