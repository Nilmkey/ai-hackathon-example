# Образ решения команды. Базовый образ организатора уже содержит llama.cpp (b13075, CPU),
# Python с зависимостями сервиса (fastapi, uvicorn, pydantic, requests) и базовую модель Qwen3.5-0.8B.
ARG BASE_IMAGE=ghcr.io/pavlentiyys/ai-hackathon-base:latest
FROM ${BASE_IMAGE}

WORKDIR /srv/tutor
COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY app/ app/
COPY prompts/ prompts/
COPY data/train.csv data/train.csv
COPY data/synth_train.csv data/synth_train.csv
COPY models/ models/
COPY docker/entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

# Контейнер оценки запускается с --read-only --tmpfs /tmp:size=512m, поэтому
# отключаем запись .pyc и направляем все временные файлы в /tmp.
ENV TUTOR_BACKEND=llamacpp \
    MODEL_PATH=/srv/tutor/models/model.gguf \
    LLAMA_URL=http://127.0.0.1:8081 \
    LLAMA_THREADS=4 \
    LLAMA_CTX=2048 \
    FEWSHOT_K=1 \
    MAX_NEW_TOKENS=240 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TMPDIR=/tmp \
    HOME=/tmp

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
