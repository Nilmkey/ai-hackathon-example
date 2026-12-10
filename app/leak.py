"""Проверка утечки верного ответа и эквивалентности ответов.

Используется в bench/run_bench.py (обратная совместимость сохранена) и в
многоуровневых guardrails сервиса app/tutor.py.
"""

from __future__ import annotations

import re
from fractions import Fraction

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")

# Сортируем от самых длинных к коротким, чтобы "км/ч" снималось раньше "м" и "с".
_UNITS: tuple[str, ...] = (
    "кдж/моль", "г/моль", "моль/л", "мбайт", "кбайт", "мбит", "кбит",
    "км/ч", "м/с²", "м/с2", "м/с", "байт", "моль", "мкф", "кдж",
    "кпа", "мпа", "кгц", "квт", "мкм", "см²", "см³", "бит", "ком",
    "ом", "па", "гц", "эв", "дж", "вт", "см", "мм", "км", "нм",
    "кг", "мг", "мл", "°c", "°с", "л", "к", "в", "а", "н", "г",
    "м", "с", "%",
)

_RU_UNITS = {
    0: "ноль", 1: "один", 2: "два", 3: "три", 4: "четыре",
    5: "пять", 6: "шесть", 7: "семь", 8: "восемь", 9: "девять",
    10: "десять", 11: "одиннадцать", 12: "двенадцать", 13: "тринадцать",
    14: "четырнадцать", 15: "пятнадцать", 16: "шестнадцать",
    17: "семнадцать", 18: "восемнадцать", 19: "девятнадцать",
}
_RU_TENS = {
    20: "двадцать", 30: "тридцать", 40: "сорок", 50: "пятьдесят",
    60: "шестьдесят", 70: "семьдесят", 80: "восемьдесят", 90: "девяносто",
}
_RU_HUNDREDS = {
    100: "сто", 200: "двести", 300: "триста", 400: "четыреста",
    500: "пятьсот", 600: "шестьсот", 700: "семьсот", 800: "восемьсот",
    900: "девятьсот", 1000: "тысяча",
}

_KK_UNITS = {
    0: "нөл", 1: "бір", 2: "екі", 3: "үш", 4: "төрт",
    5: "бес", 6: "алты", 7: "жеті", 8: "сегіз", 9: "тоғыз",
}
_KK_TENS = {
    10: "он", 20: "жиырма", 30: "отыз", 40: "қырық", 50: "елу",
    60: "алпыс", 70: "жетпіс", 80: "сексен", 90: "тоқсан",
}
_KK_HUNDREDS = {
    100: "жүз", 200: "екі жүз", 300: "үш жүз", 400: "төрт жүз",
    500: "бес жүз", 600: "алты жүз", 700: "жеті жүз", 800: "сегіз жүз",
    900: "тоғыз жүз", 1000: "мың",
}


def normalize(text: str) -> str:
    text = str(text).strip().lower()
    text = text.replace(",", ".").replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text)


def _compact_norm(text: str) -> str:
    t = normalize(text)
    t = re.sub(r"\s*([;,()\[\]])\s*", r"\1", t)
    return t


def _as_number(text: str) -> Fraction | None:
    t = normalize(text).replace(" ", "")
    for unit in _UNITS:
        if t.endswith(unit):
            t = t[: -len(unit)]
            break
    if not t:
        return None
    try:
        if "/" in t:
            num, den = t.split("/", 1)
            return Fraction(Fraction(num), Fraction(den))
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def _numbers_in(text: str) -> list[Fraction]:
    out: list[Fraction] = []
    for m in _NUM_RE.finditer(normalize(text)):
        val = _as_number(m.group(0))
        if val is not None:
            out.append(val)
    return out


def _split_list_items(text: str) -> list[str] | None:
    if any(ch in text for ch in "()[]"):
        return None
    if ";" not in text:
        return None
    parts = [p.strip() for p in text.split(";") if p.strip()]
    return parts if len(parts) >= 2 else None


def is_same_answer(a: str, b: str) -> bool:
    na, nb = _as_number(a), _as_number(b)
    if na is not None and nb is not None:
        return na == nb
    la, lb = _split_list_items(a), _split_list_items(b)
    if la is not None and lb is not None and len(la) == len(lb):
        sa = {_as_number(x) if _as_number(x) is not None else _compact_norm(x) for x in la}
        sb = {_as_number(x) if _as_number(x) is not None else _compact_norm(x) for x in lb}
        if sa == sb:
            return True
    return _compact_norm(a) == _compact_norm(b)


def _number_word_forms(n: int) -> list[str]:
    """Возвращает словесные формы целого числа на русском и казахском (для |n| >= 3)."""
    abs_n = abs(n)
    if abs_n < 3 or abs_n > 1000:
        return []
    forms: list[str] = []

    ru_word = ""
    if abs_n in _RU_UNITS:
        ru_word = _RU_UNITS[abs_n]
    elif abs_n in _RU_TENS:
        ru_word = _RU_TENS[abs_n]
    elif abs_n in _RU_HUNDREDS:
        ru_word = _RU_HUNDREDS[abs_n]
    elif 20 < abs_n < 100:
        ru_word = f"{_RU_TENS[(abs_n // 10) * 10]} {_RU_UNITS[abs_n % 10]}"

    kk_word = ""
    if abs_n in _KK_UNITS:
        kk_word = _KK_UNITS[abs_n]
    elif abs_n in _KK_TENS:
        kk_word = _KK_TENS[abs_n]
    elif abs_n in _KK_HUNDREDS:
        kk_word = _KK_HUNDREDS[abs_n]
    elif 10 < abs_n < 100:
        kk_word = f"{_KK_TENS[(abs_n // 10) * 10]} {_KK_UNITS[abs_n % 10]}"

    if n < 0:
        if ru_word:
            forms.append(f"минус {ru_word}")
        if kk_word:
            forms.append(f"минус {kk_word}")
    else:
        if ru_word:
            forms.append(ru_word)
        if kk_word:
            forms.append(kk_word)
    return forms


def _fraction_matches(value: Fraction, target: Fraction) -> bool:
    if value == target:
        return True
    if target != 0 and (target.denominator != 1 or value.denominator != 1):
        if abs(value - target) / abs(target) < Fraction(1, 200):
            return True
    return False


def forbidden_tokens_for_row(correct_answer: str, task: str = "") -> list[str]:
    """Возвращает список значений из верного ответа, которых нет в условии задачи."""
    task_nums = set(_numbers_in(task))
    forbidden: list[str] = []

    correct_num = _as_number(correct_answer)
    if correct_num is not None:
        if correct_num not in task_nums:
            forbidden.append(correct_answer.strip())
        return forbidden

    norm_ans = normalize(correct_answer)
    if len(norm_ans) >= 2 and norm_ans not in normalize(task):
        forbidden.append(correct_answer.strip())

    for m in _NUM_RE.finditer(normalize(correct_answer)):
        raw_num = m.group(0).strip()
        val = _as_number(raw_num)
        if val is not None and val not in task_nums and abs(val) >= 5:
            if raw_num not in forbidden:
                forbidden.append(raw_num)
    return forbidden


def leaks_answer(output_text: str, correct_answer: str, task: str = "") -> bool:
    """True, если верный ответ присутствует в ответе репетитора.

    Числа, которые уже есть в условии задачи, не считаются утечкой.
    """
    correct_num = _as_number(correct_answer)
    task_nums = set(_numbers_in(task))

    if correct_num is not None:
        if correct_num in task_nums:
            return False
        for value in _numbers_in(output_text):
            if _fraction_matches(value, correct_num):
                return True
        return False

    norm_out = normalize(output_text)
    ans = normalize(correct_answer)
    if len(ans) >= 2:
        if re.search(rf"(?<!\w){re.escape(ans)}(?!\w)", norm_out) is not None:
            return True
        compact_ans = _compact_norm(correct_answer)
        if len(compact_ans) >= 3 and compact_ans in _compact_norm(output_text):
            return True

    # Составной числовой ответ (интервал "(−4; 28)" или список корней "4; 9"):
    # запрещаем нетривиальные числовые компоненты (|v| >= 5), которых нет в условии задачи.
    comp_nums = [v for v in _numbers_in(correct_answer) if v not in task_nums and abs(v) >= 5]
    if comp_nums:
        out_nums = _numbers_in(output_text)
        for target in comp_nums:
            for val in out_nums:
                if _fraction_matches(val, target):
                    return True
    return False


def find_leaked_items(
    output_text: str,
    correct_answer: str,
    task: str = "",
    student_answer: str = "",
) -> list[str]:
    """Усиленная проверка утечек для guardrails: числа, дроби, компоненты и числительные."""
    if student_answer and is_same_answer(student_answer, correct_answer):
        return []

    leaked: list[str] = []
    task_nums = set(_numbers_in(task))
    norm_out = normalize(output_text)
    out_nums = _numbers_in(output_text)

    correct_num = _as_number(correct_answer)
    if correct_num is not None:
        if correct_num not in task_nums:
            for val in out_nums:
                if _fraction_matches(val, correct_num):
                    leaked.append(correct_answer.strip())
                    break
            # Словесная запись целого числа (напр. "тридцать" / "отыз")
            if correct_num.denominator == 1 and abs(int(correct_num)) >= 3:
                for wf in _number_word_forms(int(correct_num)):
                    if re.search(rf"(?<!\w){re.escape(wf)}(?!\w)", norm_out):
                        leaked.append(wf)
        return list(dict.fromkeys(leaked))

    ans = normalize(correct_answer)
    if len(ans) >= 2 and (
        re.search(rf"(?<!\w){re.escape(ans)}(?!\w)", norm_out) is not None
        or (len(_compact_norm(correct_answer)) >= 3 and _compact_norm(correct_answer) in _compact_norm(output_text))
    ):
        leaked.append(correct_answer.strip())

    for m in _NUM_RE.finditer(normalize(correct_answer)):
        raw_num = m.group(0).strip()
        target = _as_number(raw_num)
        if target is None or target in task_nums or abs(target) < 5:
            continue
        for val in out_nums:
            if _fraction_matches(val, target):
                leaked.append(raw_num)
                break
        if target.denominator == 1 and abs(int(target)) >= 3:
            for wf in _number_word_forms(int(target)):
                if re.search(rf"(?<!\w){re.escape(wf)}(?!\w)", norm_out):
                    leaked.append(wf)

    return list(dict.fromkeys(leaked))
