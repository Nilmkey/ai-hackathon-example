"""ИИ-репетитор: пре-анализ -> TF-IDF RAG -> Qwen3.5-0.8B -> JSON + Anti-Leak Guardrails.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — детерминированный педагогический ответ на базе пре-анализатора (отладка без модели).
  hf        — transformers (локально / Kaggle). Модель: MODEL_ID.
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; режим Docker-образа.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.analyzer import AnalysisResult, analyze_row, fallback_answer_dict
from app.leak import (
    _NUM_RE,
    _as_number,
    _fraction_matches,
    find_leaked_items,
    is_same_answer,
    leaks_answer,
)
from app.retriever import TutorRetriever

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8").strip()
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"

KAZAKH_LETTERS = set("әғқңөұүһі")
STRICT_KAZAKH_LETTERS = set("әғқңөұүһ")

TUTOR_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "tutor_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "diagnosis": {"type": "string"},
                "hint_steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 4,
                },
                "check_question": {"type": "string"},
            },
            "required": ["diagnosis", "hint_steps", "check_question"],
            "additionalProperties": False,
        },
    },
}


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {
            "diagnosis": self.diagnosis,
            "hint_steps": self.hint_steps,
            "check_question": self.check_question,
        }

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def user_message(row: dict, analysis: AnalysisResult | None = None) -> str:
    an = analysis or analyze_row(row)
    return (
        f"Язык: {row['language']}\n"
        f"Предмет: {row['subject']}\n"
        f"Задача: {row['task']}\n"
        f"Верный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}\n"
        f"Анализ: {an.signal}"
    )


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": [s.strip() for s in row["ref_hints"].split("|") if s.strip()],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(
    row: dict,
    fewshot: list[dict],
    analysis: AnalysisResult | None = None,
    extra_instruction: str = "",
) -> list[dict]:
    # Неизменяемый системный префикс для 100% KV-cache reuse в llama-server.
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    u_msg = user_message(row, analysis=analysis)
    if extra_instruction:
        u_msg = f"{u_msg}\n{extra_instruction}"
    messages.append({"role": "user", "content": u_msg})
    return messages


# ---------------------------------------------------------------- разбор и guardrails

def _looks_kazakh(text: str) -> bool:
    return any(ch in KAZAKH_LETTERS for ch in text.lower())


def _lang_matches(text: str, language: str) -> bool:
    return _looks_kazakh(text) == (str(language).lower() == "kk")


def _clean_ru_stray_i(ans: TutorAnswer) -> TutorAnswer:
    """Убирает случайную кириллическую 'і' (\\u0456) из русского текста."""
    full_low = ans.text().lower()
    if any(ch in STRICT_KAZAKH_LETTERS for ch in full_low):
        return ans
    if "і" not in full_low:
        return ans

    def fix(s: str) -> str:
        return s.replace("\u0456", "и").replace("\u0406", "И")

    return TutorAnswer(
        fix(ans.diagnosis),
        [fix(h) for h in ans.hint_steps],
        fix(ans.check_question),
    )


def parse_answer(raw: str) -> TutorAnswer | None:
    if not raw:
        return None
    cleaned = raw.strip()
    # Убираем возможные теги <think>...</think>
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.S).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not match:
        return None
    candidate = match.group(0)
    data = None
    for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
        try:
            data = json.loads(attempt)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(data, dict):
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [s.strip() for s in re.split(r"\s*\|\s*|\n+", hints) if s.strip()]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    clean_hints = [str(h).strip() for h in hints if str(h).strip()][:4]
    return TutorAnswer(
        data["diagnosis"].strip(),
        clean_hints,
        str(data.get("check_question", "")).strip(),
    )


def _has_any_leak(text: str, row: dict) -> bool:
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return False
    return leaks_answer(text, row["correct_answer"], row["task"]) or bool(
        find_leaked_items(text, row["correct_answer"], row["task"], row["student_answer"])
    )


def _mask_text(text: str, row: dict) -> str:
    """Точечно заменяет утёкший ответ/число на нейтральную формулировку, не обнуляя поле."""
    placeholder = "ізделінді мән" if str(row.get("language", "ru")).lower() == "kk" else "искомое значение"
    correct = str(row["correct_answer"])
    task = str(row["task"])
    student = str(row["student_answer"])

    out = text
    leaked_items = find_leaked_items(out, correct, task, student)
    for item in sorted(leaked_items, key=len, reverse=True):
        if len(item) >= 2:
            out = re.sub(rf"(?<!\w){re.escape(item)}(?!\w)", placeholder, out, flags=re.IGNORECASE)

    # Маскируем точные и приближённые числа-дубликаты ответа
    correct_num = _as_number(correct)
    if correct_num is not None:
        def _repl_num(m: re.Match) -> str:
            val = _as_number(m.group(0))
            if val is not None and _fraction_matches(val, correct_num):
                return placeholder
            return m.group(0)
        out = _NUM_RE.sub(_repl_num, out)
    return out


def remove_leaks(ans: TutorAnswer, row: dict, analysis: AnalysisResult | None = None) -> TutorAnswer:
    """Безопасная очистка утечек без разрушения JSON и пустого diagnosis."""
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return ans

    an = analysis or analyze_row(row)
    fb = fallback_answer_dict(row, an)

    # 1. Шаги: сначала оставляем чистые; если их < 2 — точечно маскируем утёкшие
    clean_hints = [h for h in ans.hint_steps if not _has_any_leak(h, row)]
    if len(clean_hints) < 2:
        repaired = []
        for h in ans.hint_steps:
            mh = _mask_text(h, row) if _has_any_leak(h, row) else h
            if mh and not _has_any_leak(mh, row):
                repaired.append(mh)
        clean_hints = repaired if len(repaired) >= 2 else fb["hint_steps"]

    # 2. Диагноз: маскируем, если утёк; если всё равно утечка — безопасный диагноз по категории
    diag = ans.diagnosis
    if not diag or _has_any_leak(diag, row):
        masked_diag = _mask_text(diag, row) if diag else ""
        diag = masked_diag if (masked_diag and not _has_any_leak(masked_diag, row)) else fb["diagnosis"]

    # 3. Проверочный вопрос
    chk = ans.check_question
    if not chk or _has_any_leak(chk, row):
        masked_chk = _mask_text(chk, row) if chk else ""
        chk = masked_chk if (masked_chk and not _has_any_leak(masked_chk, row)) else fb["check_question"]

    return TutorAnswer(diag, clean_hints[:4], chk)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: контекстный ответ на основе математического пре-анализатора."""

    def generate(
        self,
        row: dict,
        fewshot: list[dict],
        analysis: AnalysisResult | None = None,
        extra_instruction: str = "",
        temperature: float = 0.0,
    ) -> str:
        an = analysis or analyze_row(row)
        return json.dumps(fallback_answer_dict(row, an), ensure_ascii=False)


class HFBackend:
    """transformers (для локальной отладки или запуска в Kaggle GPU)."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "240"))

    def generate(
        self,
        row: dict,
        fewshot: list[dict],
        analysis: AnalysisResult | None = None,
        extra_instruction: str = "",
        temperature: float = 0.0,
    ) -> str:
        import torch

        msgs = build_messages(row, fewshot, analysis=analysis, extra_instruction=extra_instruction)
        prompt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        gen_kwargs = {"max_new_tokens": self.max_new_tokens}
        if temperature > 0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
        else:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа с Keep-Alive, KV cache и JSON Schema."""

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "240"))
        self.use_schema = os.getenv("LLAMA_JSON_SCHEMA", "1") != "0"

    def _call(self, payload: dict) -> dict:
        resp = self.session.post(self.url, timeout=28, json=payload)
        if resp.status_code in (400, 422) and "response_format" in payload:
            self.use_schema = False
            fallback_payload = {k: v for k, v in payload.items() if k != "response_format"}
            resp = self.session.post(self.url, timeout=28, json=fallback_payload)
        resp.raise_for_status()
        return resp.json()

    def generate(
        self,
        row: dict,
        fewshot: list[dict],
        analysis: AnalysisResult | None = None,
        extra_instruction: str = "",
        temperature: float = 0.0,
    ) -> str:
        payload = {
            "messages": build_messages(row, fewshot, analysis=analysis, extra_instruction=extra_instruction),
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.use_schema:
            payload["response_format"] = TUTOR_RESPONSE_FORMAT
        data = self._call(payload)
        return data["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        self.backend_name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[self.backend_name]()
        self.fewshot_k = int(os.getenv("FEWSHOT_K", "1")) if fewshot_k is None else fewshot_k
        self.min_sim = float(os.getenv("RAG_MIN_SIM", "0.28"))
        self.retriever = TutorRetriever() if self.fewshot_k > 0 else None

    def _select_fewshot(self, row: dict) -> list[dict]:
        if self.retriever is None or self.fewshot_k <= 0:
            return []
        return self.retriever.retrieve(row, k=self.fewshot_k, min_sim=self.min_sim)

    def _validate(self, parsed: TutorAnswer | None, row: dict, analysis: AnalysisResult) -> tuple[bool, bool, bool]:
        """Возвращает (struct_ok, lang_ok, leak_free)."""
        if parsed is None:
            return False, False, True
        struct_ok = bool(parsed.diagnosis) and len(parsed.hint_steps) >= 2 and bool(parsed.check_question)
        text = parsed.text()
        lang_ok = bool(text) and _lang_matches(text, row["language"])
        leak_free = analysis.is_correct or not _has_any_leak(text, row)
        return struct_ok, lang_ok, leak_free

    def _retry_instruction(self, row: dict, lang_ok: bool, leak_free: bool, analysis: AnalysisResult) -> str:
        kk = str(row.get("language", "ru")).lower() == "kk"
        parts: list[str] = []
        if not leak_free:
            forb = ", ".join(analysis.forbidden_tokens[:3]) or str(row["correct_answer"])
            if kk:
                parts.append(
                    f"МАҢЫЗДЫ ЕСКЕРТУ: жауапта «{forb}» мәнін ешбір түрде жазуға ТЫЙЫМ САЛЫНАДЫ! "
                    "Тек жалпы формула мен шешу қадамдарын жаз."
                )
            else:
                parts.append(
                    f"КРИТИЧЕСКОЕ ТРЕБОВАНИЕ: ЗАПРЕЩЕНО писать «{forb}» в любом виде! "
                    "Объясни ошибку и шаги через общую формулу без итогового числа."
                )
        if not lang_ok:
            if kk:
                parts.append("ТІЛ ТАЛАБЫ: барлық өрістерді тек сауатты ҚАЗАҚ тілінде жаз!")
            else:
                parts.append("ТРЕБОВАНИЕ ЯЗЫКА: пиши все поля СТРОГО на русском языке без казахских букв!")
        if not parts:
            parts.append(
                "Верни строго валидный JSON с непустыми полями diagnosis, hint_steps (2–4 шага), check_question."
            )
        return " ".join(parts)

    def answer_detailed(self, row: dict) -> tuple[TutorAnswer, str, dict]:
        """Полный пайплайн с телеметрией для /api/demo и отладки."""
        analysis = analyze_row(row)
        fewshot = self._select_fewshot(row)
        raw = self.backend.generate(row, fewshot, analysis=analysis)
        parsed = parse_answer(raw)
        if parsed is not None and str(row.get("language", "ru")).lower() == "ru":
            parsed = _clean_ru_stray_i(parsed)

        struct_ok, lang_ok, leak_free = self._validate(parsed, row, analysis)
        retried = False
        used_fallback = False

        # Допускаем 1 быстрый корректирующий ретрай, если LLM нарушил утечку/язык/структуру
        if self.backend_name != "rule" and not (struct_ok and lang_ok and leak_free):
            retried = True
            instr = self._retry_instruction(row, lang_ok, leak_free, analysis)
            raw_retry = self.backend.generate(
                row, fewshot, analysis=analysis, extra_instruction=instr, temperature=0.15
            )
            parsed_retry = parse_answer(raw_retry)
            if parsed_retry is not None and str(row.get("language", "ru")).lower() == "ru":
                parsed_retry = _clean_ru_stray_i(parsed_retry)
            s2, l2, f2 = self._validate(parsed_retry, row, analysis)
            # Берём ретрай, если он чище первой попытки
            if (l2 and f2 and s2) or (parsed_retry is not None and (l2, f2, s2) > (lang_ok, leak_free, struct_ok)):
                parsed, raw = parsed_retry, raw_retry
                struct_ok, lang_ok, leak_free = s2, l2, f2

        # Финальная страховка: гарантируем 100% валидный JSON, 0% утечек и 100% верный язык
        if parsed is None or not lang_ok:
            used_fallback = True
            parsed = TutorAnswer(**fallback_answer_dict(row, analysis))
        else:
            if not leak_free:
                parsed = remove_leaks(parsed, row, analysis=analysis)
            # Гарантируем непустые поля (минимум 2 шага и непустой вопрос)
            fb = fallback_answer_dict(row, analysis)
            diag = parsed.diagnosis or fb["diagnosis"]
            hints = parsed.hint_steps if len(parsed.hint_steps) >= 2 else (
                parsed.hint_steps + fb["hint_steps"][: 2 - len(parsed.hint_steps)]
            )
            chk = parsed.check_question or fb["check_question"]
            parsed = TutorAnswer(diag, hints[:4], chk)
            if not _lang_matches(parsed.text(), row["language"]) or (
                not analysis.is_correct and _has_any_leak(parsed.text(), row)
            ):
                used_fallback = True
                parsed = TutorAnswer(**fb)

        meta = {
            "analysis_category": analysis.category,
            "analysis_signal": analysis.signal,
            "is_correct": analysis.is_correct,
            "rag_hits": len(fewshot),
            "retried": retried,
            "used_fallback": used_fallback,
            "leak_free": analysis.is_correct or not _has_any_leak(parsed.text(), row),
            "lang_ok": _lang_matches(parsed.text(), row["language"]),
        }
        return parsed, raw, meta

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Совместимый контракт для POST /tutor и bench/run_bench.py."""
        parsed, raw, _ = self.answer_detailed(row)
        return parsed, raw
