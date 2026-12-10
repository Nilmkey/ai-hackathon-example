"""Генератор и валидатор Jupyter-ноутбука kaggle/train_qwen35_tutor.ipynb."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code(text: str) -> dict:
    src = text.strip() + "\n"
    py_lines = [line for line in src.splitlines() if not line.lstrip().startswith(("!", "%"))]
    ast.parse("\n".join(py_lines))
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


def main() -> None:
    cells = [
        md("""# AI Hackathon 2026 — Дообучение Qwen3.5-0.8B (LoRA SFT) и экспорт GGUF с двуязычной imatrix

**Репозиторий команды:** `https://github.com/Nilmkey/ai-hackathon-example`  
**Среда запуска:** Kaggle Notebooks · **Accelerator: GPU T4 x2** · **Internet: On**  
**Время выполнения (Run All):** ~15–25 минут.

### Что делает ноутбук (100% воспроизводимо одной кнопкой Run All):
1. Клонирует репозиторий команды и собирает сбалансированный SFT-датасет (`train.csv` с дедупликацией шаблонов + `synth_train.csv` на 60 новых тем RU/KK = **105 тем**, 50% `kk` / 50% `ru`, смесь 1-shot RAG и 0-shot).
2. Дообучает текстовый декодер `Qwen/Qwen3.5-0.8B` (мультимодальная архитектура `ImageTextToText` в `transformers>=5`, vision-башня заморожена) методом **LoRA (`r=32, alpha=64`) + NEFTune** с маскированием loss строго по JSON-ответу ассистента (`enable_thinking=False`).
3. Сливает веса LoRA обратно в базовую модель и конвертирует в GGUF через официальный `llama.cpp` тега `b13075` (точно совпадает с базовым Docker-образом жюри `ghcr.io/pavlentiyys/ai-hackathon-base:latest`).
4. Строит двуязычную матрицу важности (`llama-imatrix` на `kk + ru`) и квантует модель в `Q4_K_M`, `Q5_K_M` и `Q8_0`.
5. Прогоняет бенчмарк на `data/check.csv` через `llama-server` на 4 CPU, сравнивает `json_ok`, `leak`, `lang_ok` и `tok/s`, сохраняет лучший файл в `/kaggle/working/model.gguf` и печатает его **SHA-256** для загрузки в GitHub Release."""),

        code("""import os
# Используем 1x T4 GPU (16 ГБ VRAM), чтобы избежать конфликтов DataParallel
# у мультимодальной архитектуры Qwen3.5 (ImageTextToText) на Kaggle T4 x2.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM GB:", round(props.total_memory / 1e9, 2))"""),

        md("## 1. Клонирование репозитория и установка зависимостей (`transformers>=5` + `peft`)"),

        code("""REPO_URL = "https://github.com/Nilmkey/ai-hackathon-example.git"
REPO_DIR = "/kaggle/working/repo"
LLAMA_TAG = "b13075"
MODEL_ID = "Qwen/Qwen3.5-0.8B"

import shutil
import subprocess

if os.path.exists(REPO_DIR):
    shutil.rmtree(REPO_DIR)

subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
commit_hash = subprocess.check_output(
    ["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"], text=True
).strip()
print(f"Cloned {REPO_URL} @ {commit_hash}")
os.chdir(REPO_DIR)"""),

        code("""!pip install -q --upgrade "transformers>=5.0.0" "peft>=0.14.0" "accelerate>=1.2.0" huggingface_hub safetensors sentencepiece protobuf fastapi uvicorn pydantic requests
import peft
import transformers
print("transformers:", transformers.__version__, "| peft:", peft.__version__)"""),

        md("## 2. Сборка сбалансированного SFT-датасета (105 тем, 50/50 RU+KK) и калибровки `imatrix`"),

        code("""!python scripts/build_sft_dataset.py
!head -n 1 data/sft_train.jsonl | cut -c 1-300"""),

        md("""## 3. Загрузка `Qwen/Qwen3.5-0.8B` и настройка LoRA на текстовый декодер

> Важно: `Qwen3.5-0.8B` опубликована как `ImageTextToText` и использует гибридную архитектуру (Gated DeltaNet + Attention). Мы явно замораживаем vision-модуль и динамически подключаем LoRA ко всем линейным слоям языкового декодера."""),

        code("""import json
import re
from pathlib import Path
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

BASE_HF_DIR = "/tmp/base-hf"
MERGED_HF_DIR = "/tmp/merged-hf"

snapshot_download(MODEL_ID, local_dir=BASE_HF_DIR)
tokenizer = AutoTokenizer.from_pretrained(BASE_HF_DIR)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Грузим базовые веса в fp32 (~3.4 ГБ VRAM из 16 ГБ на T4), чтобы AMP fp16=True работал
# стабильно и без ошибок GradScaler "Attempting to unscale FP16 gradients".
try:
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(BASE_HF_DIR, torch_dtype=torch.float32)
except (ValueError, KeyError):
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(BASE_HF_DIR, torch_dtype=torch.float32)

# Замораживаем все параметры vision-части и собираем суффиксы линейных слоёв текстового декодера
linear_suffixes = set()
for name, mod in model.named_modules():
    low = name.lower()
    if isinstance(mod, torch.nn.Linear):
        if any(k in low for k in ("visual", "vision", "merger", "lm_head")):
            continue
        linear_suffixes.add(name.split(".")[-1])

for name, param in model.named_parameters():
    if any(k in name.lower() for k in ("visual", "vision", "merger")):
        param.requires_grad = False

suffix_pattern = "|".join(sorted(re.escape(s) for s in linear_suffixes))
target_regex = rf"^(?!.*(?:visual|vision|merger|lm_head)).*\\.({suffix_pattern})$"
print("Detected text-decoder linear projections:", sorted(linear_suffixes))

lora_cfg = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=target_regex,
)
model = get_peft_model(model, lora_cfg)
model.config.use_cache = False
model.enable_input_require_grads()
model.gradient_checkpointing_enable()
model.print_trainable_parameters()"""),

        md("## 4. Токенизация с маскированием loss только по ответу ассистента (`enable_thinking=False`)"),

        code("""from torch.utils.data import Dataset

MAX_SEQ_LEN = 1024


class TutorSFTDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer, max_len: int = MAX_SEQ_LEN):
        self.samples = []
        skipped = 0
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                msgs = item["messages"]
                prompt_text = tokenizer.apply_chat_template(
                    msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                full_text = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
                )
                prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
                if len(full_ids) > max_len:
                    full_ids = full_ids[:max_len]
                prompt_len = min(len(prompt_ids), len(full_ids))
                labels = [-100] * prompt_len + full_ids[prompt_len:]
                if all(v == -100 for v in labels):
                    skipped += 1
                    continue
                self.samples.append({"input_ids": full_ids, "labels": labels})
        print(f"Loaded {len(self.samples)} samples from {jsonl_path} (skipped={skipped})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [self.pad_id] * pad_n)
            attn_mask.append([1] * len(x["input_ids"]) + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


train_ds = TutorSFTDataset("data/sft_train.jsonl", tokenizer)
val_ds = TutorSFTDataset("data/sft_val.jsonl", tokenizer)
collator = PadCollator(tokenizer.pad_token_id)"""),

        md("## 5. Обучение (3 эпохи, cosine LR, NEFTune=5, fp16 на T4 Tensor Cores)"),

        code("""from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="/tmp/qwen35-tutor-lora",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,   # эффективный batch size = 16
    learning_rate=2e-4,
    warmup_ratio=0.08,
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    max_grad_norm=1.0,
    fp16=True,
    neftune_noise_alpha=5.0,
    logging_steps=20,
    eval_strategy="epoch",
    save_strategy="no",
    report_to="none",
    remove_unused_columns=False,
    dataloader_num_workers=2,
    seed=2026,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
)

train_result = trainer.train()
eval_metrics = trainer.evaluate()
print("Train metrics:", train_result.metrics)
print("Val metrics:", eval_metrics)"""),

        md("## 6. Слияние LoRA-весов и сохранение HuggingFace-чекпоинта"),

        code("""import gc

if os.path.exists(MERGED_HF_DIR):
    shutil.rmtree(MERGED_HF_DIR)
os.makedirs(MERGED_HF_DIR, exist_ok=True)

# Копируем все конфиги и файлы токенизатора из исходного снапшота Qwen3.5-0.8B
for item in Path(BASE_HF_DIR).iterdir():
    if item.is_file() and not item.name.endswith(".safetensors"):
        shutil.copy2(item, Path(MERGED_HF_DIR) / item.name)

merged = model.merge_and_unload()
merged = merged.to(dtype=torch.float16, device="cpu")
merged.save_pretrained(MERGED_HF_DIR, safe_serialization=True)
tokenizer.save_pretrained(MERGED_HF_DIR)

del trainer, model, merged
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("Saved merged checkpoint to", MERGED_HF_DIR)
!ls -lh /tmp/merged-hf"""),

        md("## 7. Конвертация в GGUF (`llama.cpp b13075`) и двуязычное `imatrix`-квантование (`Q4_K_M`, `Q5_K_M`, `Q8_0`)"),

        code("""!rm -rf /tmp/llama-src /tmp/llama-bin
!git clone -q --depth 1 --branch b13075 https://github.com/ggml-org/llama.cpp /tmp/llama-src
!pip install -q --no-deps /tmp/llama-src/gguf-py

# Скачиваем готовый бинарник b13075 для Ubuntu x64 (тот же, что в Docker-образе организатора)
!mkdir -p /tmp/llama-bin
!curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13075/llama-b13075-bin-ubuntu-x64.tar.gz | tar xz -C /tmp/llama-bin

# Конвертируем слитую модель в f16 и q8_0
!python /tmp/llama-src/convert_hf_to_gguf.py /tmp/merged-hf --outtype f16 --outfile /tmp/model-f16.gguf
!python /tmp/llama-src/convert_hf_to_gguf.py /tmp/merged-hf --outtype q8_0 --outfile /tmp/model-q8_0.gguf
!ls -lh /tmp/model-*.gguf"""),

        code("""import glob


def find_bin(name: str) -> str:
    matches = glob.glob(f"/tmp/llama-bin/**/{name}", recursive=True)
    assert matches, f"Binary {name} not found in /tmp/llama-bin"
    return matches[0]


LLAMA_SERVER = find_bin("llama-server")
LLAMA_QUANTIZE = find_bin("llama-quantize")
LLAMA_IMATRIX = find_bin("llama-imatrix")
BIN_DIR = str(Path(LLAMA_SERVER).parent)
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = BIN_DIR + ":" + env.get("LD_LIBRARY_PATH", "")

print("Using binaries from:", BIN_DIR)

# Считаем двуязычную матрицу важности (kk + ru), чтобы казахский язык не терял точность при 4/5-бит сжатии
imatrix_path = "/tmp/imatrix.dat"
use_imatrix = False
try:
    subprocess.run([
        LLAMA_IMATRIX,
        "-m", "/tmp/model-f16.gguf",
        "-f", "data/imatrix_calib.txt",
        "-o", imatrix_path,
        "-t", "4",
        "-c", "512",
        "--chunks", "32",
    ], check=True, env=env, timeout=420)
    use_imatrix = os.path.exists(imatrix_path)
    print("Bilingual imatrix computed:", imatrix_path)
except Exception as exc:
    print("imatrix skipped (fallback to standard K-quant):", exc)

for qtype, out_file in [("Q4_K_M", "/tmp/model-q4_k_m.gguf"), ("Q5_K_M", "/tmp/model-q5_k_m.gguf")]:
    cmd = [LLAMA_QUANTIZE]
    if use_imatrix:
        cmd += ["--imatrix", imatrix_path]
    cmd += ["/tmp/model-f16.gguf", out_file, qtype]
    subprocess.run(cmd, check=True, env=env)
    size_mb = Path(out_file).stat().st_size / 2**20
    print(f"Quantized {qtype}: {out_file} ({size_mb:.1f} MB)")"""),

        md("## 8. Сравнительный бенчмарк квантований на `data/check.csv` (4 CPU) и экспорт `/kaggle/working/model.gguf`"),

        code("""import hashlib
import statistics
import time
import requests
from app.tutor import Tutor
from bench.run_bench import evaluate, load_rows


def bench_gguf(gguf_path: str, limit: int | None = 40) -> dict:
    proc = subprocess.Popen(
        [
            LLAMA_SERVER, "-m", gguf_path,
            "--host", "127.0.0.1", "--port", "8081",
            "-t", "4", "-tb", "4", "-c", "2048", "-np", "1",
            "-b", "512", "-ub", "512", "-fa", "on",
            "--cache-prompt", "--cache-reuse", "64", "-cram", "512", "-sps", "0.05",
            "--reasoning", "off", "--reasoning-budget", "0",
            "--no-webui", "--log-disable",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(120):
            try:
                if requests.get("http://127.0.0.1:8081/health", timeout=1).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.25)

        os.environ["TUTOR_BACKEND"] = "llamacpp"
        os.environ["LLAMA_URL"] = "http://127.0.0.1:8081"
        os.environ["FEWSHOT_K"] = "1"
        tutor = Tutor(backend="llamacpp", fewshot_k=1)
        rows = load_rows(Path("data/check.csv"), limit)
        metrics, results = evaluate(rows, tutor.answer)

        # Оценка эффективных токенов ответа в секунду (по формуле ТЗ: токены_ответа / время_ответа)
        tps_list = []
        for r in results:
            if r["json_ok"] and not r["leak"] and r["lang_ok"] and r["answer"]:
                out_str = json.dumps(r["answer"].to_dict(), ensure_ascii=False)
                n_tok = len(tokenizer.encode(out_str, add_special_tokens=False))
                tps_list.append(n_tok / max(r["latency"], 1e-4))
        metrics["median_tok_s"] = statistics.median(tps_list) if tps_list else 0.0
        metrics["size_mb"] = Path(gguf_path).stat().st_size / 2**20
        metrics["path"] = gguf_path
        return metrics
    finally:
        proc.terminate()
        proc.wait(timeout=15)


candidates = [
    ("Q4_K_M", "/tmp/model-q4_k_m.gguf"),
    ("Q5_K_M", "/tmp/model-q5_k_m.gguf"),
    ("Q8_0",   "/tmp/model-q8_0.gguf"),
]

summary = []
for name, path in candidates:
    print(f"\\n--- Benchmarking {name} ({path}) ---")
    m = bench_gguf(path, limit=40)
    m["name"] = name
    summary.append(m)
    print(
        f"{name}: size={m['size_mb']:.0f}MB | JSON={m['json_ok']:.1%} | leak={m['leak']:.1%} | "
        f"lang={m['lang_ok']:.1%} | avg={m['latency_avg_s']:.2f}s | median_tok/s={m['median_tok_s']:.1f}"
    )

# Приоритет: Q5_K_M (максимум качества RU/KK при высокой скорости) или самый быстрый валидный вариант
valid = [m for m in summary if m["json_ok"] >= 0.99 and m["leak"] == 0.0 and m["lang_ok"] >= 0.99]
q5 = next((m for m in valid if m["name"] == "Q5_K_M"), None)
if q5 and q5["latency_avg_s"] <= 5.0:
    best = q5
elif valid:
    best = max(valid, key=lambda x: x["median_tok_s"])
else:
    best = summary[0]

final_out = Path("/kaggle/working/model.gguf")
shutil.copy2(best["path"], final_out)

h = hashlib.sha256()
with final_out.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)

print("\\n=========================================")
print(f"SELECTED WINNER: {best['name']} -> {final_out}")
print(f"Size:   {final_out.stat().st_size / 2**20:.1f} MB")
print(f"SHA256: {h.hexdigest()}")
print("=========================================")"""),

        md("## 9. Полный прогон выбранной модели на всех 100 задачах `data/check.csv` (предпросмотр качества)"),

        code("""full_m = bench_gguf("/kaggle/working/model.gguf", limit=None)
print(
    f"FULL check.csv (100): JSON={full_m['json_ok']:.1%} | leak={full_m['leak']:.1%} | "
    f"lang={full_m['lang_ok']:.1%} | avg={full_m['latency_avg_s']:.2f}s | "
    f"p95={full_m['latency_p95_s']:.2f}s | median_tok/s={full_m['median_tok_s']:.1f}"
)"""),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = ROOT / "kaggle" / "train_qwen35_tutor.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote syntax-verified notebook: {out} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
