#!/usr/bin/env bash
# Запускает оптимизированный llama-server (4 CPU, KV-кэш, без thinking) и сервис на порту 8000.
set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Нет ${MODEL_PATH} — запускаю базовую модель без дообучения (${BASE_MODEL_PATH})" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
  else
    echo "Нет модели ${MODEL_PATH}: положите GGUF-файл в models/model.gguf (см. README)" >&2
    exit 1
  fi
fi

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

LLAMA_CTX="${LLAMA_CTX:-2048}"
LLAMA_BATCH="${LLAMA_BATCH:-512}"
LLAMA_UBATCH="${LLAMA_UBATCH:-512}"

"${LLAMA_BIN}" \
  -m "${MODEL_PATH}" \
  --host 127.0.0.1 \
  --port 8081 \
  -t "${LLAMA_THREADS}" \
  -tb "${LLAMA_THREADS}" \
  -c "${LLAMA_CTX}" \
  -np 1 \
  -b "${LLAMA_BATCH}" \
  -ub "${LLAMA_UBATCH}" \
  -fa on \
  --cache-prompt \
  --cache-reuse 64 \
  -cram 512 \
  -sps 0.05 \
  --reasoning off \
  --reasoning-budget 0 \
  --no-webui \
  --log-disable &

# Ждём готовности llama-server (лимит по ТЗ — 60 секунд)
for _ in $(seq 1 240); do
  curl -sf http://127.0.0.1:8081/health >/dev/null && break
  sleep 0.25
done

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000 --log-level warning
