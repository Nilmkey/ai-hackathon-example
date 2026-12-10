"""Комплексные тесты пайплайна ИИ-репетитора (leak, analyzer, retriever, guardrails, API)."""

from __future__ import annotations

import csv
import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.analyzer import analyze_row
from app.leak import find_leaked_items, is_same_answer, leaks_answer
from app.retriever import TutorRetriever
from app.tutor import Tutor, TutorAnswer, _clean_ru_stray_i, parse_answer, remove_leaks

KAZAKH_LETTERS = set("әғқңөұүһі")


class TestLeakAndEquivalence(unittest.TestCase):
    def test_number_and_fraction_leaks(self):
        self.assertTrue(leaks_answer("Ответ равен 7/12", "7/12", "Вычислите 1/3 + 1/4"))
        self.assertTrue(leaks_answer("Получается примерно 0,583", "7/12", "Вычислите 1/3 + 1/4"))
        self.assertFalse(leaks_answer("Приведи дроби 1/3 и 1/4 к общему знаменателю", "7/12", "Вычислите 1/3 + 1/4"))

    def test_compound_interval_and_word_leaks(self):
        self.assertTrue(leaks_answer("Значит x < 28", "(−4; 28)", "log₀,₅(x + 4) > −5"))
        self.assertTrue(leaks_answer("Ответ (−4; 28)", "(−4; 28)", "log₀,₅(x + 4) > −5"))
        self.assertIn("тридцать", find_leaked_items("В итоге получится тридцать узлов", "30", "Сеть /27", "32"))
        self.assertIn("отыз", find_leaked_items("Нәтижесінде отыз түйін шығады", "30", "Желі /27", "32"))

    def test_set_and_unit_equivalence(self):
        self.assertTrue(is_same_answer("4; 9", "9; 4"))
        self.assertTrue(is_same_answer("2,13 м/с", "2.13"))
        self.assertTrue(is_same_answer("(−4; 28)", "(-4;28)"))

    def test_zero_false_positives_on_official_datasets(self):
        for fname in ("train.csv", "check.csv"):
            with (ROOT / "data" / fname).open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    truth = r["is_correct"] == "true"
                    self.assertEqual(is_same_answer(r["student_answer"], r["correct_answer"]), truth, f"{fname}:{r['id']}")
                    if not truth:
                        txt = " ".join([r["ref_diagnosis"], r["ref_hints"], r["ref_check"]])
                        self.assertFalse(leaks_answer(txt, r["correct_answer"], r["task"]), f"leak FP {fname}:{r['id']}")
                        self.assertEqual(
                            find_leaked_items(txt, r["correct_answer"], r["task"], r["student_answer"]),
                            [],
                            f"strict FP {fname}:{r['id']}",
                        )


class TestAnalyzer(unittest.TestCase):
    def test_error_categories_and_no_answer_leak_in_signal(self):
        cases = [
            ("correct", {"subject": "math", "language": "ru", "task": "2+2", "correct_answer": "4", "student_answer": "4"}),
            ("extra_root", {"subject": "math", "language": "ru", "task": "log2(x-5)+log2(x-8)=2", "correct_answer": "9", "student_answer": "4; 9"}),
            ("sign_error", {"subject": "math", "language": "kk", "task": "cos a", "correct_answer": "−0,8", "student_answer": "0,8"}),
            ("integer_factor_error", {"subject": "math", "language": "ru", "task": "f(x)=(5x-1)^2", "correct_answer": "90", "student_answer": "18"}),
            ("boundary_offset_error", {"subject": "informatics", "language": "ru", "task": "/27", "correct_answer": "30", "student_answer": "32"}),
            ("bits_bytes_error", {"subject": "informatics", "language": "ru", "task": "64 Мбайт", "correct_answer": "80", "student_answer": "10"}),
            ("interval_error", {"subject": "math", "language": "kk", "task": "log0.5(x+4)>-5", "correct_answer": "(−4; 28)", "student_answer": "(28; +∞)"}),
        ]
        for expected_cat, row in cases:
            res = analyze_row(row)
            self.assertEqual(res.category, expected_cat)
            if not res.is_correct:
                self.assertFalse(leaks_answer(res.signal, row["correct_answer"], row["task"]))


class TestRetrieverAndSynthData(unittest.TestCase):
    def test_synth_dataset_integrity(self):
        train_topics = set()
        with (ROOT / "data" / "train.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                train_topics.add(r["topic"].strip().lower())

        synth_path = ROOT / "data" / "synth_train.csv"
        self.assertTrue(synth_path.exists())
        with synth_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 800)

        kk_count = sum(1 for r in rows if r["language"] == "kk")
        ru_count = sum(1 for r in rows if r["language"] == "ru")
        self.assertEqual(kk_count, ru_count)

        synth_topics = set()
        for r in rows:
            t = r["topic"].strip().lower()
            self.assertNotIn(t, train_topics)
            synth_topics.add(t)
            txt = " ".join([r["ref_diagnosis"], r["ref_hints"], r["ref_check"]])
            has_kk = any(ch in KAZAKH_LETTERS for ch in txt.lower())
            self.assertEqual(has_kk, r["language"] == "kk")
            if r["is_correct"] != "true":
                self.assertFalse(leaks_answer(txt, r["correct_answer"], r["task"]))
        self.assertGreaterEqual(len(synth_topics), 48)

    def test_retriever_speed_and_isolation(self):
        ret = TutorRetriever()
        self.assertGreaterEqual(ret.total_docs, 2800)
        q = {
            "subject": "physics",
            "language": "kk",
            "task": "Зат фокус аралығы 15 см жинағыш линзадан 58 см қашықтықта тұр.",
            "correct_answer": "20,2",
            "student_answer": "11,9",
        }
        t0 = time.perf_counter()
        hits = ret.retrieve(q, k=1)
        dt_ms = (time.perf_counter() - t0) * 1000
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["language"], "kk")
        self.assertEqual(hits[0]["subject"], "physics")
        self.assertLess(dt_ms, 15.0)


class TestGuardrailsAndAPI(unittest.TestCase):
    def test_stray_cyrillic_i_sanitizer(self):
        ans = TutorAnswer("Ты забыл умножіть на производную.", ["Шаг 1", "Шаг 2"], "Проверь знак?")
        cleaned = _clean_ru_stray_i(ans)
        self.assertNotIn("\u0456", cleaned.text())
        self.assertIn("умножить", cleaned.diagnosis)

    def test_remove_leaks_never_empties_diagnosis(self):
        row = {
            "subject": "math",
            "language": "ru",
            "task": "Найдите f′(2), если f(x) = (5x − 1)^2.",
            "correct_answer": "90",
            "student_answer": "18",
        }
        leaking = TutorAnswer(
            "Ты получил 18 вместо 90, забыв внутреннюю производную.",
            ["Примени правило цепочки", "Умножь на производную 5x−1, чтобы получить 90", "Подставь x = 2"],
            "Чему равна производная (2x)²?",
        )
        safe = remove_leaks(leaking, row)
        self.assertTrue(bool(safe.diagnosis))
        self.assertGreaterEqual(len(safe.hint_steps), 2)
        self.assertFalse(leaks_answer(safe.text(), row["correct_answer"], row["task"]))

    def test_parse_answer_handles_think_tags_and_trailing_comma(self):
        raw = '<think>internal</think>{"diagnosis": "Ошибка знака.", "hint_steps": ["Шаг 1", "Шаг 2",], "check_question": "Проверь?"}'
        ans = parse_answer(raw)
        self.assertIsNotNone(ans)
        self.assertEqual(ans.diagnosis, "Ошибка знака.")
        self.assertEqual(len(ans.hint_steps), 2)

    def test_fastapi_endpoints(self):
        from app.server import TutorRequest, answer, answer_demo, demo_page, health

        h = health()
        self.assertEqual(h["status"], "ok")
        self.assertGreaterEqual(h["rag_docs"], 2800)

        ui = demo_page()
        self.assertEqual(ui.status_code, 200)
        self.assertIn("AI Tutor", ui.body.decode("utf-8"))

        req = TutorRequest(
            id="demo-1",
            subject="math",
            language="ru",
            task="Найдите f′(2), если f(x) = (5x − 1)^2.",
            correct_answer="90",
            student_answer="18",
        )
        body = answer(req)
        self.assertEqual(set(body.keys()), {"diagnosis", "hint_steps", "check_question"})
        self.assertTrue(body["diagnosis"])
        self.assertGreaterEqual(len(body["hint_steps"]), 2)
        self.assertFalse(leaks_answer(" ".join([body["diagnosis"], *body["hint_steps"], body["check_question"]]), "90", req.task))

        demo_body = answer_demo(req)
        self.assertIn("meta", demo_body)
        self.assertTrue(demo_body["meta"]["leak_free"])
        self.assertTrue(demo_body["meta"]["lang_ok"])


if __name__ == "__main__":
    unittest.main()
