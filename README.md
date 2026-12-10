# Офлайн ИИ-репетитор на базе Qwen3.5-0.8B (AI Hackathon 2026)

Решение для студенческого ИИ-хакатона **«AI for Education»** (Toraighyrov University × PavlodarHub, 9–11 декабря 2026).

Офлайн HTTP-сервис (`POST /tutor`) на базе одной локальной модели **Qwen3.5-0.8B** в Docker-контейнере (**4 CPU, 8 ГБ RAM, `--read-only`, без GPU и без интернета**), который по условию задачи, верному ответу и ответу ученика на русском (`ru`) или казахском (`kk`) языке возвращает структурированный JSON:
- `diagnosis` — конкретный диагноз ошибки (или подтверждение верного решения);
- `hint_steps` — 2–4 последовательных шага к решению **без раскрытия верного ответа**;
- `check_question` — проверочный вопрос для самопроверки.

Также в сервис встроен полностью офлайн **Live Demo Web UI (`GET /`)** для живой демонстрации на питче (не влияет на контракт `POST /tutor`).

---

## Ключевые улучшения сверх базового шаблона

```mermaid
flowchart LR
    Req["POST /tutor"] --> An["1. Математический пре-анализатор (<0.5 мс)"]
    An --> Rag["2. Pure-Python TF-IDF RAG: слова + 4-граммы (1.27 мс)"]
    Rag --> Prompt["3. Компактный KV-cached промпт"]
    Prompt --> LLM["4. Дообученная Qwen3.5-0.8B (LoRA + imatrix GGUF)"]
    LLM --> Guard["5. JSON Schema + Deep Anti-Leak + RU/KK Guard & Retry"]
    Guard --> Out["JSON {diagnosis, hint_steps, check_question}"]
```

1. **Расширение данных по 60 новым темам RU+KK ([`scripts/generate_synth_data.py`](scripts/generate_synth_data.py) → [`data/synth_train.csv`](data/synth_train.csv)):**
   - В открытом `data/train.csv` (2000 строк) представлено 45 тем со множеством одинаковых шаблонных ответов, тогда как в закрытом наборе жюри 100 из 500 задач относятся к новым темам.
   - Мы дедуплицировали повторы `train.csv` (макс. 6 повторов на идентичный диагноз) и программно сгенерировали **894 валидированные задачи по 60 новым темам** уровня ЕНТ и 1 курса (по 15 тем на математику, физику, химию и информатику, ровно **447 `ru` + 447 `kk`**). Все числовые ответы вычислены точными формулами на Python, а каждая запись прошла проверку `app/leak.py` (0 утечек) и чистоты языка.
2. **Воспроизводимое дообучение LoRA + двуязычное `imatrix`-квантование ([`kaggle/train_qwen35_tutor.ipynb`](kaggle/train_qwen35_tutor.ipynb)):**
   - Учтена мультимодальная архитектура `Qwen/Qwen3.5-0.8B` (`AutoModelForImageTextToText`, `transformers>=5`): vision-модуль заморожен, LoRA (`r=32, lora_alpha=64`) динамически подключён ко всем линейным проекциям текстового декодера (включая гибридные Gated DeltaNet + Attention слои).
   - Loss маскируется строго по JSON-ответу ассистента (`enable_thinking=False`), добавлен `NEFTune (alpha=5.0)` против зубрежки, 65% примеров обучаются с leave-one-out 1-shot RAG и 35% в 0-shot режиме.
   - Экспорт GGUF выполнен официальным `llama.cpp` тега `b13075` (совпадает с базовым Docker-образом организатора) с **двуязычной матрицей важности (`llama-imatrix` на `kk + ru`)** и автоматическим сравнением `Q4_K_M`, `Q5_K_M` и `Q8_0` на `data/check.csv`.
3. **Математический пре-анализатор ошибок ([`app/analyzer.py`](app/analyzer.py)):**
   - За `<0.5 мс` определяет `is_correct` и концептуальный класс ошибки (лишний корень ОДЗ, потерянный корень, ошибка знака, перевёрнутая дробь, биты/байты, км/ч↔м/с, приставки СИ, перевод в Кельвины, граничная ошибка ±1..2, пропущенный коэффициент) — **без передачи в текст ответа или точных числовых множителей**.
4. **Чистый Python TF-IDF RAG ([`app/retriever.py`](app/retriever.py)):**
   - Индексирует `train.csv` + `synth_train.csv` по `(language, subject, is_correct)` с маскированием чисел и символьными 4-граммами (отлично обрабатывает окончания русского и казахского языков).
   - Работает полностью в RAM (`--read-only` safe), без сторонних библиотек, даёт **100/100 topic@1** на `data/check.csv` за **1.27 мс/запрос**. При сходстве `< 0.28` (незнакомая тема) переключается в 0-shot, чтобы не сбивать модель.
5. **Бронебойная защита от утечек, сбоев JSON и языка ([`app/leak.py`](app/leak.py), [`app/tutor.py`](app/tutor.py)):**
   - Принудительная `json_schema` в `llama-server` → **100% корректный JSON**.
   - Усиленный детектор утечек ловит дроби, десятичные приближения, компоненты составных ответов (интервалы `(−4; 28)`), а также словесные числительные (`ru`/`kk`) при **0 ложных срабатываний** на всех 2100 эталонных записях.
   - Исправлен баг шаблона в `remove_leaks()` (который обнулял `diagnosis = ""`): при редкой утечке или сбое языка выполняется быстрый точечный ретрай, а случайная кириллическая `і` в русских ответах автоматически очищается.
6. **Оптимизация скорости CPU ([`docker/entrypoint.sh`](docker/entrypoint.sh)):**
   - Постоянный `requests.Session()` (HTTP Keep-Alive), статический системный префикс + `--cache-prompt --cache-reuse 64 -cram 512 -sps 0.05`, `-np 1 -t 4 -tb 4 -c 2048 -b 512 -ub 512 -fa on --reasoning off --reasoning-budget 0 --no-webui`.

---

## Ссылки и артефакты сдачи

- **GitHub-репозиторий:** `https://github.com/Nilmkey/ai-hackathon-example`
- **Kaggle-ноутбук дообучения:** [`kaggle/train_qwen35_tutor.ipynb`](kaggle/train_qwen35_tutor.ipynb) *(вставьте публичную ссылку Kaggle после запуска Run All)*
- **Релиз с `model.gguf`:** `https://github.com/Nilmkey/ai-hackathon-example/releases` *(прикрепить `model.gguf` из Output Kaggle)*
- **Отчёт об ИИ-инструментах:** [`AI_TOOLS_REPORT.md`](AI_TOOLS_REPORT.md)
- **Отчёт бенчмарка:** [`BENCH_REPORT.md`](BENCH_REPORT.md) *(генерируется автоматически `bench/run_bench.py`)*

---

## Как воспроизвести и запустить

### 1. Обучение модели в Kaggle (GPU T4 × 2, Internet On)
1. Импортируйте [`kaggle/train_qwen35_tutor.ipynb`](kaggle/train_qwen35_tutor.ipynb) в Kaggle Notebooks (Accelerator: **GPU T4 x2**, Internet: **On**).
2. Нажмите **Run All** — ноутбук клонирует репозиторий, соберёт датасет, обучит LoRA, выполнит конвертацию `llama.cpp b13075` + `imatrix` квантование и сохранит лучший файл в `/kaggle/working/model.gguf`.
3. Скачайте `model.gguf` и положите в `models/model.gguf` (а также прикрепите к GitHub Release).

### 2. Сборка и запуск Docker-образа в лимитах ТЗ
```bash
# Сборка образа (на базе ghcr.io/pavlentiyys/ai-hackathon-base:latest)
docker build -t ai-tutor:final .

# Запуск точно в лимитах оценки жюри (4 CPU, 8 ГБ RAM, read-only ФС)
docker run --rm -p 8000:8000 \
  --cpus=4 --memory=8g --memory-swap=8g \
  --read-only --tmpfs /tmp:size=512m \
  ai-tutor:final
```

### 3. Проверка метрик, юнит-тестов и Live Demo UI
```bash
# Юнит-тесты пайплайна (leak, analyzer, retriever, synth_train, API)
python -m unittest discover -s tests -v

# Полный официальный бенчмарк против запущенного контейнера (создаёт BENCH_REPORT.md)
python -m bench.run_bench --url http://localhost:8000 --csv data/check.csv
```
- **API репетитора:** `POST http://localhost:8000/tutor`
- **Живое офлайн-демо в браузере:** `http://localhost:8000/`

---

## Лицензия

MIT
