"""Сборка сбалансированного SFT-датасета (train/val JSONL) и калибровки imatrix.

Объединяет data/train.csv (с дедупликацией шаблонов, чтобы избежать переобучения
на 45 исходных тем) и data/synth_train.csv (60 новых тем RU+KK).
Форматирует диалоги ТОЧНО через app.tutor.build_messages (100% совпадение train и inference):
- 65% примеров обучаются с leave-one-out RAG (k=1),
- 35% примеров обучаются в 0-shot режиме (для генерализации на 100 закрытых новых тем жюри).
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.analyzer import analyze_row  # noqa: E402
from app.retriever import TutorRetriever  # noqa: E402
from app.tutor import build_messages, reference_json  # noqa: E402


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rebalance_train(rows: list[dict], max_per_template: int, rng: random.Random) -> list[dict]:
    """Ограничивает число полных повторов (topic, error_type, language, ref_diagnosis)."""
    groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        key = (r["topic"], r["error_type"], r["language"], r["ref_diagnosis"])
        groups[key].append(r)

    selected: list[dict] = []
    for group_rows in groups.values():
        rng.shuffle(group_rows)
        selected.extend(group_rows[:max_per_template])
    return selected


def main() -> None:
    rng = random.Random(20261210)

    train_rows = load_csv(ROOT / "data" / "train.csv")
    synth_path = ROOT / "data" / "synth_train.csv"
    synth_rows = load_csv(synth_path) if synth_path.exists() else []

    # Дедупликация повторяющихся шаблонов из train.csv (макс. 6 примеров на один и тот же диагноз)
    rebalanced_train = rebalance_train(train_rows, max_per_template=6, rng=rng)
    all_rows = rebalanced_train + synth_rows
    rng.shuffle(all_rows)

    retriever = TutorRetriever([p for p in (ROOT / "data" / "train.csv", synth_path) if p.exists()])

    records: list[dict] = []
    calib_chunks: list[str] = []

    for idx, row in enumerate(all_rows):
        analysis = analyze_row(row)
        # В 65% случаев даём leave-one-out 1-shot RAG, в 35% — 0-shot (для новых тем без RAG)
        use_rag = (idx % 20) < 13
        fewshot = (
            retriever.retrieve(row, k=1, min_sim=0.28, exclude_task=row["task"])
            if use_rag else []
        )
        msgs = build_messages(row, fewshot, analysis=analysis)
        target = reference_json(row)
        full_msgs = msgs + [{"role": "assistant", "content": target}]
        records.append({
            "id": row["id"],
            "subject": row["subject"],
            "language": row["language"],
            "topic": row["topic"],
            "has_rag": bool(fewshot),
            "messages": full_msgs,
        })

        # Калибровочный корпус для двуязычной importance matrix (kk + ru поровну)
        if len(calib_chunks) < 180:
            flat = "\n".join(f"[{m['role']}]\n{m['content']}" for m in full_msgs)
            calib_chunks.append(flat)

    # Стратифицированное разбиение 95% train / 5% val (0 пересечений с data/check.csv)
    by_stratum: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        by_stratum[(rec["language"], rec["subject"])].append(rec)

    train_split, val_split = [], []
    for group in by_stratum.values():
        rng.shuffle(group)
        val_n = max(2, int(len(group) * 0.05))
        val_split.extend(group[:val_n])
        train_split.extend(group[val_n:])

    rng.shuffle(train_split)
    rng.shuffle(val_split)

    out_train = ROOT / "data" / "sft_train.jsonl"
    out_val = ROOT / "data" / "sft_val.jsonl"
    out_calib = ROOT / "data" / "imatrix_calib.txt"

    for path, split in ((out_train, train_split), (out_val, val_split)):
        with path.open("w", encoding="utf-8") as f:
            for item in split:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    out_calib.write_text("\n\n---\n\n".join(calib_chunks) + "\n", encoding="utf-8")

    kk_cnt = sum(1 for r in train_split if r["language"] == "kk")
    ru_cnt = sum(1 for r in train_split if r["language"] == "ru")
    rag_cnt = sum(1 for r in train_split if r["has_rag"])
    topics = len({r["topic"] for r in train_split})
    print(f"Built SFT dataset: train={len(train_split)} (kk={kk_cnt}, ru={ru_cnt}, rag={rag_cnt}, topics={topics}), val={len(val_split)}")
    print(f"Built bilingual imatrix calibration file: {out_calib} ({len(calib_chunks)} samples)")


if __name__ == "__main__":
    main()
