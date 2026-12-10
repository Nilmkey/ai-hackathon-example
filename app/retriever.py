"""Быстрый офлайн TF-IDF ретривер (слова + символьные 4-граммы) на чистом Python.

Работает полностью в RAM (совместимо с --read-only контейнером жюри), не требует
внешних ML-библиотек, индексирует data/train.csv и data/synth_train.csv за <100 мс
и ищет ближайший пример в бакете (language, subject, is_correct) за ~1 мс.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from app.leak import is_same_answer, normalize

_NUM_MASK_RE = re.compile(r"-?\d+(?:[.,]\d+)?")
_WORD_RE = re.compile(r"[a-zа-яёәғқңөұүһі]+", re.IGNORECASE)


def _extract_features(text: str) -> Counter[str]:
    cleaned = _NUM_MASK_RE.sub(" <num> ", text.lower())
    words = _WORD_RE.findall(cleaned)
    feats: Counter[str] = Counter()
    for w in words:
        if len(w) >= 2:
            feats[f"w:{w}"] += 1.0
        if len(w) >= 4:
            padded = f"^{w}$"
            for i in range(len(padded) - 3):
                feats[f"c:{padded[i:i+4]}"] += 0.5
    return feats


class TutorRetriever:
    """Индекс похожих задач, сегментированный по (language, subject, is_correct)."""

    def __init__(self, csv_paths: list[Path] | None = None):
        root = Path(__file__).resolve().parent.parent
        if csv_paths is None:
            candidates = [root / "data" / "train.csv", root / "data" / "synth_train.csv"]
            csv_paths = [p for p in candidates if p.exists()]

        self._buckets: dict[tuple[str, str, bool], list[dict]] = defaultdict(list)
        self._idf: dict[tuple[str, str, bool], dict[str, float]] = {}
        self._vecs: dict[tuple[str, str, bool], list[dict[str, float]]] = {}
        self.total_docs = 0

        for path in csv_paths:
            if not path.exists():
                continue
            with path.open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if not (row.get("ref_diagnosis") and row.get("ref_hints") and row.get("ref_check")):
                        continue
                    is_corr = row.get("is_correct", "").lower() == "true"
                    key = (row.get("language", "ru").lower(), row.get("subject", "").lower(), is_corr)
                    self._buckets[key].append(row)
                    self.total_docs += 1

        self._build_index()

    def _build_index(self) -> None:
        for key, rows in self._buckets.items():
            n = len(rows)
            df: Counter[str] = Counter()
            raw_feats: list[Counter[str]] = []
            for row in rows:
                fc = _extract_features(row.get("task", ""))
                raw_feats.append(fc)
                for feat in fc:
                    df[feat] += 1

            idf = {feat: math.log((n + 1.0) / (cnt + 1.0)) + 1.0 for feat, cnt in df.items()}
            self._idf[key] = idf

            vecs: list[dict[str, float]] = []
            for fc in raw_feats:
                vec: dict[str, float] = {}
                norm_sq = 0.0
                for feat, tf in fc.items():
                    w = (1.0 + math.log(tf)) * idf[feat]
                    vec[feat] = w
                    norm_sq += w * w
                inv_norm = 1.0 / math.sqrt(norm_sq) if norm_sq > 0 else 1.0
                vecs.append({feat: w * inv_norm for feat, w in vec.items()})
            self._vecs[key] = vecs

    def retrieve(
        self,
        row: dict,
        k: int = 1,
        min_sim: float = 0.28,
        exclude_task: str | None = None,
        exclude_topic: str | None = None,
    ) -> list[dict]:
        """Возвращает до k наиболее похожих примеров с косинусным сходством >= min_sim."""
        if k <= 0:
            return []

        is_corr = is_same_answer(
            str(row.get("student_answer", "")),
            str(row.get("correct_answer", "")),
        )
        key = (str(row.get("language", "ru")).lower(), str(row.get("subject", "")).lower(), is_corr)
        rows = self._buckets.get(key)
        if not rows:
            return []

        idf = self._idf[key]
        q_fc = _extract_features(str(row.get("task", "")))
        q_vec: dict[str, float] = {}
        norm_sq = 0.0
        for feat, tf in q_fc.items():
            if feat in idf:
                w = (1.0 + math.log(tf)) * idf[feat]
                q_vec[feat] = w
                norm_sq += w * w
        if norm_sq <= 0:
            return []
        inv_norm = 1.0 / math.sqrt(norm_sq)
        q_vec = {feat: w * inv_norm for feat, w in q_vec.items()}

        ex_task_norm = normalize(exclude_task) if exclude_task else None
        ex_topic_norm = exclude_topic.strip().lower() if exclude_topic else None

        scored: list[tuple[float, dict]] = []
        for cand_row, cand_vec in zip(rows, self._vecs[key]):
            if ex_task_norm and normalize(cand_row.get("task", "")) == ex_task_norm:
                continue
            if ex_topic_norm and cand_row.get("topic", "").strip().lower() == ex_topic_norm:
                continue
            # Скалярное произведение по меньшему словарю
            if len(q_vec) <= len(cand_vec):
                sim = sum(w * cand_vec.get(f, 0.0) for f, w in q_vec.items())
            else:
                sim = sum(w * q_vec.get(f, 0.0) for f, w in cand_vec.items())
            if sim >= min_sim:
                scored.append((sim, cand_row))

        scored.sort(key=lambda x: x[0], reverse=True)
        picked: list[dict] = []
        seen_diag: set[str] = set()
        for _, cand in scored:
            diag = cand.get("ref_diagnosis", "")
            if diag in seen_diag:
                continue
            seen_diag.add(diag)
            picked.append(cand)
            if len(picked) >= k:
                break
        return picked
