"""HTTP-сервис ИИ-репетитора: POST /tutor (контракт жюри) + GET / (офлайн Live Demo UI).

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.tutor import Tutor

ROOT = Path(__file__).resolve().parent
DEMO_HTML_PATH = ROOT / "static" / "index.html"

app = FastAPI(title="AI Tutor — Qwen3.5-0.8B Offline Edition")
tutor = Tutor()


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


@app.get("/", response_class=HTMLResponse)
def demo_page():
    if DEMO_HTML_PATH.exists():
        return HTMLResponse(DEMO_HTML_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>AI Tutor is running. Use POST /tutor.</h1>")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "backend": tutor.backend_name,
        "rag_docs": tutor.retriever.total_docs if tutor.retriever else 0,
    }


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.model_dump())
    if parsed is None:
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()


@app.post("/api/demo")
def answer_demo(req: TutorRequest):
    """Расширенный эндпоинт для живого демо на питче (не влияет на контракт POST /tutor)."""
    t0 = time.perf_counter()
    parsed, _, meta = tutor.answer_detailed(req.model_dump())
    elapsed = time.perf_counter() - t0
    ans_dict = parsed.to_dict()
    text_len = len(parsed.text())
    approx_tokens = max(1, round(text_len / 3.1))
    return {
        **ans_dict,
        "meta": {
            **meta,
            "latency_ms": round(elapsed * 1000, 1),
            "approx_tokens": approx_tokens,
            "tok_per_sec": round(approx_tokens / max(elapsed, 1e-4), 1),
            "backend": tutor.backend_name,
        },
    }
