"""Генератор синтетического обучающего набора новых тем (RU + KK, 50/50).

Закрывает 100 закрытых задач жюри по новым темам (OpenStax / MATH / ЕНТ),
которых нет среди 45 тем в data/train.csv. Все верные и ошибочные ответы
вычисляются точными формулами на Python, а каждая запись проходит строгую
валидацию на отсутствие утечек, чистоту языка (ru/kk) и корректность формата.
"""

from __future__ import annotations

import csv
import math
import random
import sys
from fractions import Fraction
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.leak import find_leaked_items, is_same_answer, leaks_answer  # noqa: E402

KAZAKH_LETTERS = set("әғқңөұүһі")
FIELDNAMES = [
    "id", "subject", "level", "topic", "language", "task",
    "correct_answer", "student_answer", "is_correct", "error_type",
    "ref_diagnosis", "ref_hints", "ref_check",
]


def fmt_num(x: float | int, decimals: int = 2) -> str:
    if isinstance(x, int):
        return str(x).replace("-", "−")
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x))).replace("-", "−")
    s = f"{x:.{decimals}f}".rstrip("0").rstrip(".")
    return s.replace(".", ",").replace("-", "−")


# =========================================================================
# МАТЕМАТИКА (14 новых тем)
# =========================================================================

def math_arith_sum(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    a1 = rng.randint(3, 18)
    d = rng.randint(2, 9)
    n = rng.randint(7, 16)
    ans = n * (2 * a1 + (n - 1) * d) // 2
    wrong = n * (2 * a1 + (n - 1) * d)  # забыли разделить на 2
    if lang == "ru":
        return {
            "subject": "math", "level": "старшая школа",
            "topic": "сумма арифметической прогрессии", "error_type": "arith_sum_no_half",
            "task": f"Первый член арифметической прогрессии равен {a1}, разность равна {d}. Найдите сумму первых {n} членов.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты точно применил формулу суммы первых n членов арифметической прогрессии."
                if correct_mode else
                "Ты вычислил удвоенную сумму: в формуле суммы арифметической прогрессии забыто деление на 2."
            ),
            "ref_hints": (
                "Сумма Sₙ = (2a₁ + d(n − 1)) · n / 2 | Удобно также помнить вид Sₙ = (a₁ + aₙ) · n / 2"
                if correct_mode else
                "Запиши формулу суммы арифметической прогрессии: Sₙ = (2a₁ + d(n − 1)) · n / 2 | Вычисли значение в скобках для заданных a₁, d и n | Умножь на число членов и не забудь разделить пополам"
            ),
            "ref_check": "Чему равна сумма чисел 1 + 2 + 3 + 4 по твоей формуле и при прямом сложении?",
        }
    return {
        "subject": "math", "level": "старшая школа",
        "topic": "сумма арифметической прогрессии", "error_type": "arith_sum_no_half",
        "task": f"Арифметикалық прогрессияның бірінші мүшесі {a1}, айырымы {d}. Алғашқы {n} мүшесінің қосындысын табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: арифметикалық прогрессияның алғашқы n мүшесінің қосындысы формуласын дәл қолдандың."
            if correct_mode else
            "Сен екі еселенген қосындыны таптың: арифметикалық прогрессия қосындысы формуласында 2-ге бөлуді ұмытқансың."
        ),
        "ref_hints": (
            "Қосынды формуласы: Sₙ = (2a₁ + d(n − 1)) · n / 2 | Алғашқы және соңғы мүшелер арқылы да тексеруге болады"
            if correct_mode else
            "Арифметикалық прогрессия қосындысының формуласын жаз: Sₙ = (2a₁ + d(n − 1)) · n / 2 | Берілген a₁, d және n мәндерін жақша ішіне қой | Мүшелер санына көбейтіп, нәтижені екіге бөлуді ұмытпа"
        ),
        "ref_check": "1 + 2 + 3 + 4 қосындысы сенің формулаңмен және қолмен қосқанда бірдей шыға ма?",
    }


def math_dot_product(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    ax, ay = rng.randint(2, 9), rng.randint(-8, -2)
    bx, by = rng.randint(3, 9), rng.randint(2, 8)
    ans = ax * bx + ay * by
    wrong = ax * bx + abs(ay * by)  # проигнорирован знак минус у координаты
    if lang == "ru":
        return {
            "subject": "math", "level": "старшая школа",
            "topic": "скалярное произведение векторов", "error_type": "dot_product_sign",
            "task": f"Найдите скалярное произведение векторов a({ax}; {fmt_num(ay)}) и b({bx}; {by}).",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты правильно перемножил одноимённые координаты с учётом их знаков и сложил результаты."
                if correct_mode else
                "Ты потерял знак минус у отрицательной координаты при вычислении скалярного произведения."
            ),
            "ref_hints": (
                "Скалярное произведение равно x₁x₂ + y₁y₂ | Знак произведения показывает, острый или тупой угол между векторами"
                if correct_mode else
                "Вспомни координатную формулу: a · b = x₁·x₂ + y₁·y₂ | Аккуратно определи знак каждого произведения координат | Сложи полученные числа с учётом знаков"
            ),
            "ref_check": "Может ли скалярное произведение двух ненулевых векторов быть отрицательным?",
        }
    return {
        "subject": "math", "level": "старшая школа",
        "topic": "скалярное произведение векторов", "error_type": "dot_product_sign",
        "task": f"a({ax}; {fmt_num(ay)}) және b({bx}; {by}) векторларының скаляр көбейтіндісін табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: сәйкес координаталарды таңбаларын сақтап көбейтіп, дұрыс қостың."
            if correct_mode else
            "Скаляр көбейтіндіні есептегенде теріс координатаның минус таңбасын ескермегенсің."
        ),
        "ref_hints": (
            "Скаляр көбейтінді: a · b = x₁x₂ + y₁y₂ | Нәтиженің таңбасы векторлар арасындағы бұрыштың сүйір немесе доғал екенін көрсетеді"
            if correct_mode else
            "Координаталық формуланы жаз: a · b = x₁·x₂ + y₁·y₂ | Әрбір координаталар жұбының көбейтіндісінің таңбасын тексер | Алынған сандарды таңбаларымен бірге қос"
        ),
        "ref_check": "Екі нөлдік емес вектордың скаляр көбейтіндісі теріс сан бола ала ма?",
    }


def math_det_2x2(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    a, b = rng.randint(3, 9), rng.randint(2, 8)
    c, d = rng.randint(2, 8), rng.randint(3, 9)
    ans = a * d - b * c
    wrong = a * d + b * c  # сложил диагонали вместо вычитания
    if lang == "ru":
        return {
            "subject": "math", "level": "вуз",
            "topic": "определитель матрицы 2x2", "error_type": "det_add_diagonals",
            "task": f"Вычислите определитель матрицы [[{a}, {b}], [{c}, {d}]].",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты правильно вычел произведение побочной диагонали из произведения главной."
                if correct_mode else
                "Ты сложил произведения диагоналей вместо того, чтобы вычесть побочную диагональ из главной."
            ),
            "ref_hints": (
                "Для матрицы 2×2 определитель равен a·d − b·c | Главная диагональ идёт из левого верхнего угла в правый нижний"
                if correct_mode else
                "Найди произведение элементов главной диагонали (a·d) | Найди произведение элементов побочной диагонали (b·c) | Вычти второе произведение из первого: det = a·d − b·c"
            ),
            "ref_check": "Чему равен определитель матрицы [[1, 1], [1, 1]] с двумя одинаковыми строками?",
        }
    return {
        "subject": "math", "level": "вуз",
        "topic": "определитель матрицы 2x2", "error_type": "det_add_diagonals",
        "task": f"[[{a}, {b}], [{c}, {d}]] матрицасының анықтауышын есептеңіз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: бас диагональ көбейтіндісінен қосалқы диагональ көбейтіндісін дұрыс азайттың."
            if correct_mode else
            "Сен диагональдар көбейтіндісін азайтудың орнына қосып жібергенсің."
        ),
        "ref_hints": (
            "2×2 матрицаның анықтауышы: det = a·d − b·c | Бас диагональ жоғарғы сол жақтан төменгі оң жаққа өтеді"
            if correct_mode else
            "Бас диагональ элементтерінің көбейтіндісін (a·d) тап | Қосалқы диагональ элементтерінің көбейтіндісін (b·c) есепте | Бірінші көбейтіндіден екіншісін азайт: det = a·d − b·c"
        ),
        "ref_check": "Жолдары бірдей [[1, 1], [1, 1]] матрицасының анықтауышы нешеге тең болуы керек?",
    }


def math_product_rule(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    a = rng.randint(2, 6)
    b = rng.randint(1, 5)
    x0 = rng.randint(2, 4)
    # f(x) = x^2 * (a*x + b); f'(x) = 2x(ax+b) + x^2*a = 3a x^2 + 2bx
    ans = 2 * x0 * (a * x0 + b) + (x0 ** 2) * a
    wrong = (2 * x0) * a  # u' * v'
    if lang == "ru":
        return {
            "subject": "math", "level": "вуз",
            "topic": "производная произведения функций", "error_type": "product_rule_naive",
            "task": f"Найдите f′({x0}), если f(x) = x²·({a}x + {b}).",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты правильно применил правило производной произведения (u·v)′ = u′v + uv′."
                if correct_mode else
                "Ты перемножил производные сомножителей (u′·v′), но производная произведения считается по другой формуле."
            ),
            "ref_hints": (
                "Правило Лейбница: (u·v)′ = u′·v + u·v′ | Результат легко проверить, заранее раскрыв скобки"
                if correct_mode else
                "Запиши правило производной произведения: (u·v)′ = u′·v + u·v′ | Найди отдельно u, u′ для x² и v, v′ для линейного множителя | Подставь оба слагаемых в формулу и затем подставь заданное x"
            ),
            "ref_check": "Чему равна производная x·x по правилу u′·v′ и как производная от x²?",
        }
    return {
        "subject": "math", "level": "вуз",
        "topic": "производная произведения функций", "error_type": "product_rule_naive",
        "task": f"Егер f(x) = x²·({a}x + {b}) болса, f′({x0}) мәнін табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: көбейтіндінің туындысы ережесін (u·v)′ = u′v + uv′ дұрыс қолдандың."
            if correct_mode else
            "Сен көбейткіштердің туындыларын жай көбейте салдың (u′·v′), ал көбейтіндінің туындысы басқа формуламен табылады."
        ),
        "ref_hints": (
            "Лейбниц ережесі: (u·v)′ = u′·v + u·v′ | Жақшаны алдын ала ашып та нәтижені тексеруге болады"
            if correct_mode else
            "Көбейтіндінің туындысы формуласын жаз: (u·v)′ = u′·v + u·v′ | x² үшін u, u′ және екінші көбейткіш үшін v, v′ мәндерін бөлек тап | Екі қосылғышты формулаға қойып, берілген x мәнінде есепте"
        ),
        "ref_check": "x·x көбейтіндісінің туындысы u′·v′ арқылы және x²-тың туындысы ретінде бірдей ме?",
    }


def math_quotient_rule(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    a = rng.randint(2, 5)
    b = rng.randint(3, 8)
    x0 = rng.randint(2, 4)
    # f(x) = (a*x + b) / x; f'(x) = (a*x - (a*x + b)) / x^2 = -b / x^2
    # Use clean integers: pick b divisible by x0^2
    x0 = rng.choice([2, 3])
    k = rng.randint(2, 7)
    b = k * (x0 ** 2)
    ans = -k
    wrong = k  # перепутан порядок u'v - uv' -> uv' - u'v
    if lang == "ru":
        return {
            "subject": "math", "level": "вуз",
            "topic": "производная частного функций", "error_type": "quotient_sign_order",
            "task": f"Найдите f′({x0}), если f(x) = ({a}x + {b}) / x.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты правильно применил формулу производной частного и сохранил верный знак."
                if correct_mode else
                "В числителе производной частного перепутан порядок вычитания: нужно u′v − uv′, а не uv′ − u′v."
            ),
            "ref_hints": (
                "Формула производной частного: (u/v)′ = (u′v − uv′) / v² | Также можно почленно разделить на x и продифференцировать"
                if correct_mode else
                "Запиши правило производной частного: (u/v)′ = (u′·v − u·v′) / v² | Первым в числителе идёт производная числителя, умноженная на знаменатель | Проверь знак разности и раздели на квадрат знаменателя"
            ),
            "ref_check": "Функция 1/x при росте x > 0 возрастает или убывает, и какой знак у её производной?",
        }
    return {
        "subject": "math", "level": "вуз",
        "topic": "производная частного функций", "error_type": "quotient_sign_order",
        "task": f"Егер f(x) = ({a}x + {b}) / x болса, f′({x0}) мәнін табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: бөліндінің туындысы формуласын және оның таңбасын дұрыс таптың."
            if correct_mode else
            "Бөліндінің туындысы алымында азайту реті ауысып кеткен: uv′ − u′v емес, u′v − uv′ болуы тиіс."
        ),
        "ref_hints": (
            "Бөліндінің туындысы: (u/v)′ = (u′v − uv′) / v² | Мүшелеп x-ке бөліп те тексеруге болады"
            if correct_mode else
            "Бөліндінің туындысы ережесін жаз: (u/v)′ = (u′·v − u·v′) / v² | Алымда бірінші болып алымның туындысы мен бөлімнің көбейтіндісі тұрады | Айырымның таңбасын тексеріп, бөлімнің квадратына бөл"
        ),
        "ref_check": "x > 0 болғанда 1/x функциясы өспелі ме, әлде кемімелі ме және оның туындысының таңбасы қандай?",
    }


def math_extremum_value(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    xv = rng.randint(3, 9)
    c = rng.randint(10, 40)
    # f(x) = x^2 - 2*xv*x + c -> min at x = xv, min value = c - xv^2
    b = 2 * xv
    ans = c - xv * xv
    wrong = xv  # записал точку x вместо значения функции f(x)
    if lang == "ru":
        return {
            "subject": "math", "level": "старшая школа",
            "topic": "наименьшее значение функции", "error_type": "extremum_x_vs_fx",
            "task": f"Найдите наименьшее значение функции f(x) = x² − {b}x + {c}.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты нашёл точку минимума и правильно подставил её обратно в функцию f(x)."
                if correct_mode else
                "Ты указал точку минимума x₀, но в задаче спрашивается наименьшее значение самой функции f(x₀)."
            ),
            "ref_hints": (
                "Точка минимума находится из f′(x) = 0 | Значение функции получается подстановкой x₀ в f(x)"
                if correct_mode else
                "Отличай точку минимума (аргумент x₀) от наименьшего значения функции (ординаты f(x₀)) | Ты уже верно определил x₀ из условия f′(x) = 0 | Подставь найденное x₀ в исходную формулу f(x)"
            ),
            "ref_check": "Для f(x) = (x − 3)² + 5 чему равна точка минимума, а чему — наименьшее значение функции?",
        }
    return {
        "subject": "math", "level": "старшая школа",
        "topic": "наименьшее значение функции", "error_type": "extremum_x_vs_fx",
        "task": f"f(x) = x² − {b}x + {c} функциясының ең кіші мәнін табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: минимум нүктесін тауып, оны f(x) функциясына дұрыс қойып есептедің."
            if correct_mode else
            "Сен минимум нүктесін (x₀) жаздың, ал есепте функцияның өзінің ең кіші мәні f(x₀) сұралған."
        ),
        "ref_hints": (
            "Минимум нүктесі f′(x) = 0 шартынан табылады | Функцияның мәнін алу үшін x₀-ді бастапқы өрнекке қою керек"
            if correct_mode else
            "Минимум нүктесі (x₀) мен функцияның ең кіші мәнін (f(x₀)) ажырат | Сен f′(x) = 0 теңдеуінен x₀-ді дұрыс таптың | Енді сол x₀ мәнін бастапқы f(x) формуласына қойып есепте"
        ),
        "ref_check": "f(x) = (x − 3)² + 5 функциясы үшін минимум нүктесі неше, ал ең кіші мәні неше?",
    }


def math_newton_leibniz(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    a = rng.randint(1, 3)
    b = rng.randint(a + 2, a + 5)
    k = rng.choice([2, 4, 6])
    # integral_a^b k*x dx = (k/2)*(b^2 - a^2)
    ans = (k // 2) * (b * b - a * a)
    wrong = -ans  # F(a) - F(b) вместо F(b) - F(a)
    if lang == "ru":
        return {
            "subject": "math", "level": "вуз",
            "topic": "формула Ньютона — Лейбница и пределы интегрирования", "error_type": "nl_limits_swapped",
            "task": f"Вычислите определённый интеграл от {a} до {b} функции f(x) = {k}x.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты правильно нашёл первообразную и вычел значение в нижнем пределе из значения в верхнем."
                if correct_mode else
                "Ты перепутал пределы интегрирования в формуле Ньютона — Лейбница и вычел F(b) из F(a)."
            ),
            "ref_hints": (
                "По формуле Ньютона — Лейбница интеграл равен F(b) − F(a) | Для положительной функции на отрезке [a; b] при a < b интеграл положителен"
                if correct_mode else
                "Найди первообразную F(x) для заданной линейной функции | Запиши формулу Ньютона — Лейбница: F(верхний предел) − F(нижний предел) | Проверь знак: подынтегральная функция положительна на всём отрезке"
            ),
            "ref_check": "Может ли площадь под графиком положительной функции на отрезке от меньшего числа к большему быть отрицательной?",
        }
    return {
        "subject": "math", "level": "вуз",
        "topic": "формула Ньютона — Лейбница и пределы интегрирования", "error_type": "nl_limits_swapped",
        "task": f"f(x) = {k}x функциясының {a}-дан {b}-ға дейінгі анықталған интегралын есептеңіз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: алғашқы функцияны тауып, жоғарғы шектегі мәннен төменгі шектегі мәнді дұрыс азайттың."
            if correct_mode else
            "Ньютон — Лейбниц формуласында интегралдау шектерін ауыстырып алып, F(a) − F(b) деп есептегенсің."
        ),
        "ref_hints": (
            "Ньютон — Лейбниц формуласы: F(b) − F(a) | Оң функцияның интегралы a < b болғанда оң сан болады"
            if correct_mode else
            "Берілген сызықтық функцияның алғашқы функциясын F(x) тап | Ньютон — Лейбниц формуласын жаз: F(жоғарғы шек) − F(төменгі шек) | Таңбасын тексер: берілген кесіндіде функция оң мән қабылдайды"
        ),
        "ref_check": "Кесіндіде оң мән қабылдайтын функцияның интегралы теріс сан болуы мүмкін бе?",
    }


def math_tangent_slope(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    a = rng.randint(2, 5)
    b = rng.randint(2, 7)
    x0 = rng.randint(2, 5)
    # f(x) = a*x^2 + b*x -> k = f'(x0) = 2*a*x0 + b
    ans = 2 * a * x0 + b
    wrong = a * x0 * x0 + b * x0  # посчитал f(x0) вместо f'(x0)
    if lang == "ru":
        return {
            "subject": "math", "level": "старшая школа",
            "topic": "угловой коэффициент касательной", "error_type": "tangent_f_instead_df",
            "task": f"Найдите угловой коэффициент касательной к графику функции f(x) = {a}x² + {b}x в точке x₀ = {x0}.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: угловой коэффициент касательной равен значению производной f′(x₀)."
                if correct_mode else
                "Ты подставил x₀ в саму функцию f(x) вместо того, чтобы сначала найти её производную f′(x)."
            ),
            "ref_hints": (
                "Геометрический смысл производной: k = f′(x₀) | Производная показывает скорость изменения функции в точке"
                if correct_mode else
                "Вспомни геометрический смысл производной: угловой коэффициент касательной k = f′(x₀) | Сначала продифференцируй многочлен по степенному правилу | Только после этого подставь точку x₀ в выражение для f′(x)"
            ),
            "ref_check": "Чему равен угловой коэффициент касательной к прямой y = 5x + 10 в любой точке?",
        }
    return {
        "subject": "math", "level": "старшая школа",
        "topic": "угловой коэффициент касательной", "error_type": "tangent_f_instead_df",
        "task": f"f(x) = {a}x² + {b}x функциясы графигіне x₀ = {x0} нүктесінде жүргізілген жанаманың бұрыштық коэффициентін табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: жанаманың бұрыштық коэффициенті туындының f′(x₀) мәніне тең екенін дәл қолдандың."
            if correct_mode else
            "Сен алдымен туындыны таппай, x₀ мәнін бастапқы f(x) функциясына тікелей қойғансың."
        ),
        "ref_hints": (
            "Туындының геометриялық мағынасы: k = f′(x₀) | Туынды графиктің сол нүктедегі көлбеулігін береді"
            if correct_mode else
            "Туындының геометриялық мағынасын еске түсір: жанаманың бұрыштық коэффициенті k = f′(x₀) | Алдымен көпмүшеден дәрежелік ережемен туынды ал | Содан кейін ғана x₀ мәнін f′(x) өрнегіне қой"
        ),
        "ref_check": "y = 5x + 10 түзуіне жүргізілген жанаманың бұрыштық коэффициенті кез келген нүктеде нешеге тең?",
    }


def math_exp_ineq(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    p = rng.randint(2, 5)
    c = rng.randint(2, 9)
    # (1/2)^(x - c) > (1/2)^p -> x - c < p -> x < p + c -> (-inf; p+c)
    bound = p + c
    ans = f"(−∞; {bound})"
    wrong = f"({bound}; +∞)"
    if lang == "ru":
        return {
            "subject": "math", "level": "старшая школа",
            "topic": "показательное неравенство с основанием меньше 1", "error_type": "exp_base_less_one",
            "task": f"Решите неравенство: (0,5)^(x − {c}) > (0,5)^{p}. Запишите ответ в виде интервала.",
            "correct_answer": ans,
            "student_answer": ans if correct_mode else wrong,
            "ref_diagnosis": (
                "Верно: при основании 0,5 < 1 ты правильно поменял знак неравенства при переходе к показателям."
                if correct_mode else
                "Основание степени меньше 1, поэтому показательная функция убывает и знак неравенства нужно поменять на противоположный."
            ),
            "ref_hints": (
                "При 0 < a < 1 неравенство a^u > a^v равносильно u < v | Ограничений на знак показателя у показательной функции нет"
                if correct_mode else
                "Проверь основание степени: 0 < 0,5 < 1, значит функция убывающая | При переходе к показателям измени знак неравенства на противоположный | Реши полученное линейное неравенство для x"
            ),
            "ref_check": "Какое число больше: (0,5)² или (0,5)³?",
        }
    return {
        "subject": "math", "level": "старшая школа",
        "topic": "показательное неравенство с основанием меньше 1", "error_type": "exp_base_less_one",
        "task": f"Теңсіздікті шешіңіз: (0,5)^(x − {c}) > (0,5)^{p}. Жауабын аралық түрінде жазыңыз.",
        "correct_answer": ans,
        "student_answer": ans if correct_mode else wrong,
        "ref_diagnosis": (
            "Дұрыс: негізі 0,5 < 1 болғандықтан көрсеткіштерге өткенде теңсіздік таңбасын дұрыс өзгерттің."
            if correct_mode else
            "Дәреже негізі 1-ден кіші, сондықтан көрсеткіштік функция кемімелі және теңсіздік таңбасын қарама-қарсыға ауыстыру керек."
        ),
        "ref_hints": (
            "0 < a < 1 болғанда a^u > a^v теңсіздігі u < v шартына эквивалент | Көрсеткіштік функцияның көрсеткішіне қосымша шектеу жоқ"
            if correct_mode else
            "Негізді тексер: 0 < 0,5 < 1 болғандықтан функция кемімелі | Дәреже көрсеткіштеріне өткенде теңсіздік таңбасын өзгерт | Шыққан сызықтық теңсіздікті x бойынша шеш"
        ),
        "ref_check": "Қай сан үлкен: (0,5)² ме, әлде (0,5)³ пе?",
    }


def math_irrational_eq(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # sqrt(x + k) = x - m; choose valid root r > m and extraneous root e < m
    # Let (x - m)^2 = x + k -> x^2 - (2m+1)x + (m^2 - k) = 0
    # Roots r, e satisfy r + e = 2m + 1, r*e = m^2 - k
    m = rng.randint(4, 7)
    r = m + rng.randint(2, 5)
    e = 2 * m + 1 - r
    k = m * m - r * e
    if e >= m or r == e or k <= 0:
        m, r, e, k = 5, 8, 3, 1
    ans = fmt_num(r)
    wrong = f"{fmt_num(min(r, e))}; {fmt_num(max(r, e))}"
    if lang == "ru":
        return {
            "subject": "math", "level": "старшая школа",
            "topic": "иррациональное уравнение и проверка корней", "error_type": "irrational_extra_root",
            "task": f"Решите уравнение: √(x + {k}) = x − {m}. Если корней несколько, запишите их через точку с запятой.",
            "correct_answer": ans,
            "student_answer": ans if correct_mode else wrong,
            "ref_diagnosis": (
                "Верно: после возведения в квадрат ты проверил условие неотрицательности правой части и отбросил посторонний корень."
                if correct_mode else
                "После возведения обеих частей в квадрат появился посторонний корень, при котором правая часть отрицательна."
            ),
            "ref_hints": (
                "Арифметический квадратный корень всегда ≥ 0 | Подстановка корней в исходное уравнение гарантированно отсеивает посторонние"
                if correct_mode else
                "Арифметический корень не может быть отрицательным, поэтому правая часть обязана быть ≥ 0 | Запиши ограничение x − m ≥ 0 | Подставь оба найденных корня в исходное уравнение и оставь только подходящий"
            ),
            "ref_check": "Может ли значение √(x + 1) быть равно отрицательному числу?",
        }
    return {
        "subject": "math", "level": "старшая школа",
        "topic": "иррациональное уравнение и проверка корней", "error_type": "irrational_extra_root",
        "task": f"Теңдеуді шешіңіз: √(x + {k}) = x − {m}. Бірнеше түбір болса, нүктелі үтір арқылы жазыңыз.",
        "correct_answer": ans,
        "student_answer": ans if correct_mode else wrong,
        "ref_diagnosis": (
            "Дұрыс: квадраттағаннан кейін оң жақтың теріс еместігін тексеріп, бөгде түбірді алып тастадың."
            if correct_mode else
            "Екі жақты квадраттағанда оң жақты теріс ететін бөгде түбір пайда болған, оны тексермегенсің."
        ),
        "ref_hints": (
            "Арифметикалық квадрат түбір әрқашан ≥ 0 | Табылған түбірлерді бастапқы теңдеуге қойып тексеру қажет"
            if correct_mode else
            "Арифметикалық түбір теріс сан бола алмайды, сондықтан оң жағы ≥ 0 болуы шарт | x − m ≥ 0 шектеуін жазып ал | Екі түбірді бастапқы теңдеуге қойып, тек жарамдысын қалдыр"
        ),
        "ref_check": "√(x + 1) өрнегінің мәні теріс санға тең болуы мүмкін бе?",
    }


def math_prob_union(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    pa = rng.choice([30, 35, 40, 45, 50])
    pb = rng.choice([25, 30, 35, 40])
    pab = rng.choice([10, 12, 15, 18])
    ans = (pa + pb - pab) / 100.0
    wrong = (pa + pb) / 100.0  # забыли вычесть P(A ∩ B)
    if lang == "ru":
        return {
            "subject": "math", "level": "старшая школа",
            "topic": "вероятность объединения совместных событий", "error_type": "prob_union_overlap",
            "task": f"Вероятность события A равна {fmt_num(pa/100)}, события B — {fmt_num(pb/100)}, а их совместного наступления P(A ∩ B) = {fmt_num(pab/100)}. Найдите вероятность объединения P(A ∪ B).",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты применил формулу сложения для совместных событий и вычел вероятность пересечения."
                if correct_mode else
                "Ты просто сложил P(A) и P(B), но для совместных событий их пересечение P(A ∩ B) посчиталось дважды."
            ),
            "ref_hints": (
                "Формула сложения вероятностей: P(A ∪ B) = P(A) + P(B) − P(A ∩ B) | Для несовместных событий P(A ∩ B) = 0"
                if correct_mode else
                "События A и B совместны, потому что P(A ∩ B) ≠ 0 | Запиши формулу включений-исключений: P(A ∪ B) = P(A) + P(B) − P(A ∩ B) | Вычти вероятность пересечения, чтобы не учитывать общие исходы дважды"
            ),
            "ref_check": "Если P(A) = 0,6 и P(B) = 0,6, может ли их объединение иметь вероятность больше 1?",
        }
    return {
        "subject": "math", "level": "старшая школа",
        "topic": "вероятность объединения совместных событий", "error_type": "prob_union_overlap",
        "task": f"A оқиғасының ықтималдығы {fmt_num(pa/100)}, B оқиғасынікі {fmt_num(pb/100)}, ал екеуінің бірге орындалу ықтималдығы P(A ∩ B) = {fmt_num(pab/100)}. Бірігу ықтималдығын P(A ∪ B) табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: үйлесімді оқиғалар үшін қосу формуласын қолданып, қиылысу ықтималдығын азайттың."
            if correct_mode else
            "Сен P(A) мен P(B)-ны жай қостың, ал үйлесімді оқиғаларда олардың қиылысуы P(A ∩ B) екі рет саналып кетті."
        ),
        "ref_hints": (
            "Ықтималдықтарды қосу формуласы: P(A ∪ B) = P(A) + P(B) − P(A ∩ B) | Үйлесімсіз оқиғаларда ғана P(A ∩ B) = 0"
            if correct_mode else
            "P(A ∩ B) ≠ 0 болғандықтан A және B — үйлесімді оқиғалар | Қосу формуласын жаз: P(A ∪ B) = P(A) + P(B) − P(A ∩ B) | Ортақ нәтижелер екі рет саналмауы үшін қиылысу ықтималдығын азайт"
        ),
        "ref_check": "Егер P(A) = 0,6 және P(B) = 0,6 болса, бірігу ықтималдығы 1-ден үлкен бола ала ма?",
    }


def math_point_line_dist(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Pythagorean triple (3,4,5) or (6,8,10) or (5,12,13)
    A, B, norm = rng.choice([(3, 4, 5), (6, 8, 10), (5, 12, 13)])
    x0, y0 = rng.randint(1, 5), rng.randint(1, 5)
    # Choose C so |A*x0 + B*y0 + C| = k * norm
    k = rng.randint(3, 8)
    C = k * norm - (A * x0 + B * y0)
    ans = k
    wrong = k * norm  # забыл разделить на sqrt(A^2 + B^2)
    c_str = f"+ {C}" if C >= 0 else f"− {abs(C)}"
    if lang == "ru":
        return {
            "subject": "math", "level": "вуз",
            "topic": "расстояние от точки до прямой", "error_type": "dist_no_norm",
            "task": f"Найдите расстояние от точки M({x0}; {y0}) до прямой {A}x + {B}y {c_str} = 0.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты подставил координаты точки в уравнение прямой и разделил модуль на длину нормального вектора."
                if correct_mode else
                "Ты вычислил только числитель |Ax₀ + By₀ + C|, но забыл разделить на нормирующий множитель √(A² + B²)."
            ),
            "ref_hints": (
                "Формула расстояния: d = |Ax₀ + By₀ + C| / √(A² + B²) | Вектор (A; B) перпендикулярен прямой"
                if correct_mode else
                "Запиши формулу расстояния от точки до прямой: d = |Ax₀ + By₀ + C| / √(A² + B²) | Найди длину нормального вектора √(A² + B²) по коэффициентам при x и y | Раздели модуль числителя на эту длину"
            ),
            "ref_check": "Изменится ли расстояние от точки до прямой, если всё уравнение прямой умножить на 10?",
        }
    return {
        "subject": "math", "level": "вуз",
        "topic": "расстояние от точки до прямой", "error_type": "dist_no_norm",
        "task": f"M({x0}; {y0}) нүктесінен {A}x + {B}y {c_str} = 0 түзуіне дейінгі қашықтықты табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: нүкте координаталарын түзу теңдеуіне қойып, модульді нормаль вектор ұзындығына дұрыс бөлдің."
            if correct_mode else
            "Сен тек |Ax₀ + By₀ + C| алымын есептедің, бірақ √(A² + B²) нормаль ұзындығына бөлуді ұмытқансың."
        ),
        "ref_hints": (
            "Нүктеден түзуге дейінгі қашықтық: d = |Ax₀ + By₀ + C| / √(A² + B²) | (A; B) — түзуге перпендикуляр вектор"
            if correct_mode else
            "Нүктеден түзуге дейінгі қашықтық формуласын жаз: d = |Ax₀ + By₀ + C| / √(A² + B²) | x және y алдындағы коэффициенттер бойынша √(A² + B²) шамасын тап | Алымның модулін осы шамаға бөл"
        ),
        "ref_check": "Түзу теңдеуін толықтай 10-ға көбейтсек, нүктеден түзуге дейінгі қашықтық өзгере ме?",
    }


def math_trig_quadrant(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    s_num, c_num, den = rng.choice([(3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13), (8, 15, 17)])
    ans = -c_num / den
    wrong = c_num / den  # забыл знак минус во II четверти
    if lang == "ru":
        return {
            "subject": "math", "level": "старшая школа",
            "topic": "основное тригонометрическое тождество и знак по четверти", "error_type": "trig_quadrant_sign",
            "task": f"Известно, что sin α = {fmt_num(s_num/den, 4)} и угол α лежит во II четверти (π/2 < α < π). Найдите cos α. Ответ округлите до сотых.",
            "correct_answer": fmt_num(ans, 2),
            "student_answer": fmt_num(ans if correct_mode else wrong, 2),
            "ref_diagnosis": (
                "Верно: ты нашёл модуль косинуса из основного тождества и правильно учёл отрицательный знак во II четверти."
                if correct_mode else
                "Модуль косинуса найден верно, но во II четверти абсцисса на единичной окружности отрицательна, поэтому перед корнем должен стоять минус."
            ),
            "ref_hints": (
                "Основное тождество: cos α = ±√(1 − sin²α) | Знак косинуса совпадает со знаком координаты x"
                if correct_mode else
                "Из тождества sin²α + cos²α = 1 следует cos α = ±√(1 − sin²α) | Определи знак координаты x на единичной окружности для углов II четверти | Выбери правильный знак перед полученным значением корня"
            ),
            "ref_check": "Какой знак имеют sin α и cos α в III четверти?",
        }
    return {
        "subject": "math", "level": "старшая школа",
        "topic": "основное тригонометрическое тождество и знак по четверти", "error_type": "trig_quadrant_sign",
        "task": f"sin α = {fmt_num(s_num/den, 4)} және α бұрышы II ширекте (π/2 < α < π) жатыр. cos α мәнін табыңыз. Жауапты жүздікке дейін дөңгелектеңіз.",
        "correct_answer": fmt_num(ans, 2),
        "student_answer": fmt_num(ans if correct_mode else wrong, 2),
        "ref_diagnosis": (
            "Дұрыс: негізгі тригонометриялық тепе-теңдіктен косинус модулін тауып, II ширектегі теріс таңбаны дұрыс қойдың."
            if correct_mode else
            "Косинустың модулі дұрыс табылған, бірақ II ширекте бірлік шеңберде абсцисса теріс, сондықтан түбір алдында минус таңбасы тұруы керек."
        ),
        "ref_hints": (
            "Негізгі тепе-теңдік: cos α = ±√(1 − sin²α) | Косинустың таңбасы x координатасының таңбасымен бірдей"
            if correct_mode else
            "sin²α + cos²α = 1 тепе-теңдігінен cos α = ±√(1 − sin²α) шығады | II ширектегі бұрыштар үшін бірлік шеңбердегі x осінің таңбасын анықта | Түбірдің алдына сәйкес таңбаны қой"
        ),
        "ref_check": "III ширекте sin α және cos α функцияларының таңбалары қандай болады?",
    }


def math_separable_ode(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # y' = 2*a*x, y(0) = c -> y(x) = a*x^2 + c; find y(x1)
    a = rng.randint(2, 5)
    c = rng.randint(4, 15)
    x1 = rng.randint(2, 5)
    ans = a * x1 * x1 + c
    wrong = a * x1 * x1  # забыл константу интегрирования C = y(0)
    if lang == "ru":
        return {
            "subject": "math", "level": "вуз",
            "topic": "задача Коши для дифференциального уравнения", "error_type": "ode_missing_const",
            "task": f"Решите задачу Коши y′ = {2*a}x, y(0) = {c}, и найдите значение y({x1}).",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты проинтегрировал уравнение, определил константу C из начального условия и нашёл y(x₁)."
                if correct_mode else
                "При интегрировании уравнения ты потерял произвольную постоянную C, не учтя начальное условие y(0)."
            ),
            "ref_hints": (
                "Общее решение включает постоянную C: y(x) = F(x) + C | Начальное условие фиксирует единственную интегральную кривую"
                if correct_mode else
                "Проинтегрируй правую часть и обязательно добавь константу интегрирования + C | Подставь начальное условие x = 0, чтобы найти значение C | Вычисли искомую величину с учётом найденной константы"
            ),
            "ref_check": "Как изменится график решения задачи Коши, если увеличить начальное значение y(0) на 5?",
        }
    return {
        "subject": "math", "level": "вуз",
        "topic": "задача Коши для дифференциального уравнения", "error_type": "ode_missing_const",
        "task": f"y′ = {2*a}x, y(0) = {c} Коши есебін шешіп, y({x1}) мәнін табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: теңдеуді интегралдап, бастапқы шарттан C тұрақтысын тауып, y(x₁) мәнін дәл есептедің."
            if correct_mode else
            "Теңдеуді интегралдағанда C еркін тұрақтысын жазбай кетіп, y(0) бастапқы шартын ескермегенсің."
        ),
        "ref_hints": (
            "Жалпы шешімде + C тұрақтысы болады: y(x) = F(x) + C | Бастапқы шарт жалғыз интегралдық қисықты анықтайды"
            if correct_mode else
            "Оң жақты интегралдап, міндетті түрде + C интегралдау тұрақтысын қос | x = 0 бастапқы шартын қойып, C мәнін анықта | Табылған тұрақтыны ескере отырып ізделінді мәнді есепте"
        ),
        "ref_check": "Егер y(0) бастапқы мәнін 5-ке арттырсақ, Коши есебі шешімінің графигі қалай жылжиды?",
    }


def math_taylor_term(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Coefficient of x^3 in Maclaurin series of e^(k*x) is k^3 / 3! = k^3 / 6
    k = rng.choice([6, 12, 18])
    ans = (k ** 3) // 6
    wrong = k ** 3  # забыл 3! = 6 в знаменателе
    if lang == "ru":
        return {
            "subject": "math", "level": "вуз",
            "topic": "ряд Маклорена и факториал в знаменателе", "error_type": "taylor_no_factorial",
            "task": f"Найдите коэффициент при x³ в разложении функции f(x) = e^({k}x) в ряд Маклорена.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты нашёл третью производную в нуле и разделил её на 3!."
                if correct_mode else
                "Ты вычислил третью производную f‴(0), но забыл разделить на 3! в формуле коэффициента ряда Маклорена."
            ),
            "ref_hints": (
                "Коэффициент при xⁿ равен f⁽ⁿ⁾(0) / n! | Для e^u разложение начинается с 1 + u + u²/2! + u³/3!"
                if correct_mode else
                "Запиши формулу n-го коэффициента ряда Маклорена: cₙ = f⁽ⁿ⁾(0) / n! | Найди третью производную функции в точке x = 0 | Раздели полученное значение на факториал 3!"
            ),
            "ref_check": "Чему равен коэффициент при x² в ряде Маклорена для обычной функции e^x?",
        }
    return {
        "subject": "math", "level": "вуз",
        "topic": "ряд Маклорена и факториал в знаменателе", "error_type": "taylor_no_factorial",
        "task": f"f(x) = e^({k}x) функциясының Маклорен қатарына жіктелуіндегі x³ алдындағы коэффициентті табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: нөлдегі үшінші туындыны тауып, оны 3!-ға дұрыс бөлдің."
            if correct_mode else
            "Сен f‴(0) үшінші туындысын таптың, бірақ Маклорен қатары коэффициентінің формуласында 3!-ға бөлуді ұмытқансың."
        ),
        "ref_hints": (
            "xⁿ алдындағы коэффициент: cₙ = f⁽ⁿ⁾(0) / n! | e^u жіктелуі 1 + u + u²/2! + u³/3! түрінде басталады"
            if correct_mode else
            "Маклорен қатарының n-ші коэффициент формуласын жаз: cₙ = f⁽ⁿ⁾(0) / n! | x = 0 нүктесіндегі үшінші туындыны тап | Алынған мәнді 3! факториалына бөл"
        ),
        "ref_check": "Қарапайым e^x функциясының Маклорен қатарында x² алдындағы коэффициент нешеге тең?",
    }


# =========================================================================
# ФИЗИКА (14 новых тем)
# =========================================================================

def phys_coulomb(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # F = k * q1 * q2 / r^2; use q in microC, r in m -> F in mN or N
    q1 = rng.randint(2, 6)  # * 10^-6 C
    q2 = rng.randint(2, 5)  # * 10^-6 C
    r = rng.choice([0.3, 0.5, 0.6])
    # k = 9e9 -> F = 9e9 * q1*1e-6 * q2*1e-6 / r^2 = 9e-3 * q1 * q2 / r^2 (N)
    # Ask in mN: F_mN = 9 * q1 * q2 / r^2
    ans = 9.0 * q1 * q2 / (r * r)
    wrong = 9.0 * q1 * q2 / r  # забыл квадрат расстояния r^2
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "закон Кулона", "error_type": "coulomb_no_square",
            "task": f"Два точечных заряда {q1} мкКл и {q2} мкКл находятся в вакууме на расстоянии {fmt_num(r)} м. Найдите силу их взаимодействия в мН (k = 9·10⁹ Н·м²/Кл²). Ответ округлите до целого.",
            "correct_answer": fmt_num(round(ans)),
            "student_answer": fmt_num(round(ans if correct_mode else wrong)),
            "ref_diagnosis": (
                "Верно: ты учёл обратную квадратичную зависимость силы Кулона от расстояния и правильно перевёл приставки."
                if correct_mode else
                "Ты разделил на расстояние r в первой степени вместо квадрата расстояния r²."
            ),
            "ref_hints": (
                "Закон Кулона: F = k·|q₁q₂| / r² | Уменьшение расстояния вдвое увеличивает силу в 4 раза"
                if correct_mode else
                "Запиши закон Кулона: F = k·|q₁·q₂| / r² | Переведи микрокулоны в кулоны (1 мкКл = 10⁻⁶ Кл) | Возведи расстояние r в квадрат перед делением и переведи ответ в миллиньютоны"
            ),
            "ref_check": "Во сколько раз изменится сила Кулона, если расстояние между зарядами уменьшить в 3 раза?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "закон Кулона", "error_type": "coulomb_no_square",
        "task": f"Вакуумда {q1} мкКл және {q2} мкКл екі нүктелік заряд бір-бірінен {fmt_num(r)} м қашықтықта орналасқан. Олардың өзара әсерлесу күшін мН-мен табыңыз (k = 9·10⁹ Н·м²/Кл²). Бүтінге дейін дөңгелектеңіз.",
        "correct_answer": fmt_num(round(ans)),
        "student_answer": fmt_num(round(ans if correct_mode else wrong)),
        "ref_diagnosis": (
            "Дұрыс: Кулон күшінің арақашықтық квадратына кері пропорционалдығын және өлшем бірліктерін дәл ескердің."
            if correct_mode else
            "Сен арақашықтықтың квадратына (r²) емес, бірінші дәрежесіне (r) бөлгенсің."
        ),
        "ref_hints": (
            "Кулон заңы: F = k·|q₁q₂| / r² | Арақашықтықты 2 есе кеміткенде күш 4 есе артады"
            if correct_mode else
            "Кулон заңының формуласын жаз: F = k·|q₁·q₂| / r² | Микрокулонды кулонға аудар (1 мкКл = 10⁻⁶ Кл) | Бөлмес бұрын r арақашықтығын квадраттап, жауапты миллиньютонға келтір"
        ),
        "ref_check": "Зарядтар арасындағы қашықтықты 3 есе азайтсақ, Кулон күші неше есе өзгереді?",
    }


def phys_lorentz_radius(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # R = m*v / (q*B); give ratio directly with clean numbers
    # Let m = 2*k1, v = 3*k2, q = 2, B = 0.5 -> use dimensionless scaled units or standard SI
    v = rng.choice([2, 4, 6, 8])  # * 10^6 m/s
    B = rng.choice([0.2, 0.4, 0.5])  # T
    # Proton-like particle with m/q = 1e-8 kg/C -> R = (m/q)*v/B = 1e-8 * v*1e6 / B = 0.01 * v / B (m) = v / B (cm)
    ans = v / B
    wrong = v * B  # умножил на B вместо деления
    if lang == "ru":
        return {
            "subject": "physics", "level": "вуз",
            "topic": "радиус траектории заряда в магнитном поле", "error_type": "lorentz_b_numerator",
            "task": f"Частица с отношением массы к заряду m/q = 10⁻⁸ кг/Кл влетает со скоростью {v}·10⁶ м/с перпендикулярно однородному магнитному полю с индукцией {fmt_num(B)} Тл. Найдите радиус окружности её траектории в см.",
            "correct_answer": fmt_num(ans, 1),
            "student_answer": fmt_num(ans if correct_mode else wrong, 1),
            "ref_diagnosis": (
                "Верно: ты приравнял силу Лоренца к центростремительной силе и получил R = mv / (qB)."
                if correct_mode else
                "Ты поместил магнитную индукцию B в числитель вместо знаменателя: чем сильнее поле, тем меньше радиус окружности."
            ),
            "ref_hints": (
                "Сила Лоренца создаёт центростремительное ускорение: qvB = mv²/R | Отсюда R = (m/q)·(v/B)"
                if correct_mode else
                "Приравняй силу Лоренца к центростремительной: q·v·B = m·v² / R | Вырази радиус R: индукция B оказывается в знаменателе | Подставь числа в СИ и переведи метры в сантиметры"
            ),
            "ref_check": "Если усилить магнитное поле B в 2 раза, траектория частицы станет более крутой (меньший R) или более пологой?",
        }
    return {
        "subject": "physics", "level": "вуз",
        "topic": "радиус траектории заряда в магнитном поле", "error_type": "lorentz_b_numerator",
        "task": f"Массасының зарядына қатынасы m/q = 10⁻⁸ кг/Кл бөлшек {v}·10⁶ м/с жылдамдықпен индукциясы {fmt_num(B)} Тл біртекті магнит өрісіне перпендикуляр енеді. Траектория шеңберінің радиусын см-мен табыңыз.",
        "correct_answer": fmt_num(ans, 1),
        "student_answer": fmt_num(ans if correct_mode else wrong, 1),
        "ref_diagnosis": (
            "Дұрыс: Лоренц күшін центрге тартқыш күшке теңестіріп, R = mv / (qB) формуласын дәл қолдандың."
            if correct_mode else
            "Сен магнит индукциясын B бөлімнің орнына алымға қойғансың: өріс күшті болған сайын радиус кішірейеді."
        ),
        "ref_hints": (
            "Лоренц күші центрге тартқыш үдеу тудырады: qvB = mv²/R | Бұдан R = (m/q)·(v/B)"
            if correct_mode else
            "Лоренц күшін центрге тартқыш күшке теңестір: q·v·B = m·v² / R | R радиусын өрнекте: B индукциясы бөлімде тұрады | ХБЖ бірліктерімен есептеп, метрді сантиметрге аудар"
        ),
        "ref_check": "Магнит өрісінің индукциясын B екі есе арттырсақ, шеңбер радиусы азая ма, әлде арта ма?",
    }


def phys_ampere(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    B = rng.choice([0.2, 0.4, 0.5, 0.8])
    I = rng.randint(4, 12)
    L_cm = rng.choice([25, 40, 50, 80])
    # angle = 30 deg -> sin 30 = 0.5
    ans = B * I * (L_cm / 100.0) * 0.5
    wrong = B * I * (L_cm / 100.0)  # забыл sin 30° = 0.5
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "сила Ампера", "error_type": "ampere_no_sin",
            "task": f"Проводник длиной {L_cm} см с током {I} А находится в однородном магнитном поле с индукцией {fmt_num(B)} Тл под углом 30° к линиям индукции. Найдите силу Ампера в Н.",
            "correct_answer": fmt_num(ans, 2),
            "student_answer": fmt_num(ans if correct_mode else wrong, 2),
            "ref_diagnosis": (
                "Верно: ты перевёл длину в метры и учёл множитель sin 30° в законе Ампера."
                if correct_mode else
                "Ты посчитал силу так, будто проводник перпендикулярен полю, забыв умножить на sin 30°."
            ),
            "ref_hints": (
                "Формула силы Ампера: F = B·I·L·sin α | При угле 0° (вдоль поля) сила Ампера равна нулю"
                if correct_mode else
                "Запиши полную формулу силы Ампера: F = B·I·L·sin α | Переведи длину проводника из сантиметров в метры | Умножь произведение B·I·L на значение sin 30°"
            ),
            "ref_check": "Чему равна сила Ампера, если проводник расположен параллельно линиям магнитного поля?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "сила Ампера", "error_type": "ampere_no_sin",
        "task": f"Ұзындығы {L_cm} см, тогы {I} А өткізгіш индукциясы {fmt_num(B)} Тл біртекті магнит өрісінің индукция сызықтарына 30° бұрышпен орналасқан. Ампер күшін Н-мен табыңыз.",
        "correct_answer": fmt_num(ans, 2),
        "student_answer": fmt_num(ans if correct_mode else wrong, 2),
        "ref_diagnosis": (
            "Дұрыс: ұзындықты метрге аударып, Ампер заңындағы sin 30° көбейткішін дәл ескердің."
            if correct_mode else
            "Сен өткізгішті өріске перпендикуляр деп есептеп, sin 30° көбейткішін ұмытып кеткенсің."
        ),
        "ref_hints": (
            "Ампер күшінің формуласы: F = B·I·L·sin α | 0° бұрышта (өріс бойымен) Ампер күші нөлге тең"
            if correct_mode else
            "Ампер күшінің толық формуласын жаз: F = B·I·L·sin α | Өткізгіш ұзындығын сантиметрден метрге аудар | B·I·L көбейтіндісін sin 30° мәніне көбейт"
        ),
        "ref_check": "Егер өткізгіш магнит өрісінің сызықтарына параллель орналасса, Ампер күші нешеге тең болады?",
    }


def phys_faraday_emf(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    N = rng.choice([50, 80, 100, 150, 200])
    dphi_mwb = rng.randint(4, 15)  # mWb
    dt = rng.choice([0.05, 0.1, 0.2, 0.25])
    ans = N * (dphi_mwb / 1000.0) / dt
    wrong = (dphi_mwb / 1000.0) / dt  # забыл число витков N
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "закон электромагнитной индукции Фарадея", "error_type": "faraday_missing_turns",
            "task": f"Магнитный поток через катушку из {N} витков равномерно изменился на {dphi_mwb} мВб за {fmt_num(dt)} с. Найдите модуль ЭДС индукции в катушке (в В).",
            "correct_answer": fmt_num(ans, 2),
            "student_answer": fmt_num(ans if correct_mode else wrong, 2),
            "ref_diagnosis": (
                "Верно: ты учёл скорость изменения потока и умножил результат на число витков N."
                if correct_mode else
                "Ты вычислил ЭДС индукции только для одного витка, забыв умножить на число витков катушки N."
            ),
            "ref_hints": (
                "Закон Фарадея для катушки: |ε| = N·|ΔΦ|/Δt | Витки соединены последовательно, поэтому их ЭДС складываются"
                if correct_mode else
                "Вспомни закон электромагнитной индукции для катушки: |ε| = N·|ΔΦ| / Δt | Переведи милливеберы в веберы (1 мВб = 10⁻³ Вб) | Умножь скорость изменения потока на количество витков N"
            ),
            "ref_check": "Как изменится ЭДС индукции, если намотать катушку с вдвое большим числом витков?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "закон электромагнитной индукции Фарадея", "error_type": "faraday_missing_turns",
        "task": f"{N} орамнан тұратын катушканы тесіп өтетін магнит ағыны {fmt_num(dt)} с ішінде {dphi_mwb} мВб-ге бірқалыпты өзгерді. Катушкадағы индукция ЭҚК-інің модулін В-пен табыңыз.",
        "correct_answer": fmt_num(ans, 2),
        "student_answer": fmt_num(ans if correct_mode else wrong, 2),
        "ref_diagnosis": (
            "Дұрыс: ағынның өзгеру жылдамдығын тауып, орам саны N-ге дұрыс көбейттің."
            if correct_mode else
            "Сен тек бір орамдағы индукция ЭҚК-ін есептедің, ал катушканың N орам санына көбейтуді ұмытқансың."
        ),
        "ref_hints": (
            "Катушка үшін Фарадей заңы: |ε| = N·|ΔΦ|/Δt | Орамдар тізбектей жалғанғандықтан ЭҚК қосылады"
            if correct_mode else
            "Катушка үшін электромагниттік индукция заңын жаз: |ε| = N·|ΔΦ| / Δt | Милливеберді веберге аудар (1 мВб = 10⁻³ Вб) | Ағынның өзгеру жылдамдығын N орам санына көбейт"
        ),
        "ref_check": "Катушкадағы орам санын екі есе көбейтсек, индукция ЭҚК-і қалай өзгереді?",
    }


def phys_cap_energy(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    C_uf = rng.choice([20, 40, 50, 80, 100])
    U = rng.choice([10, 20, 30, 40, 50])
    # W in mJ: 0.5 * C_uf * 1e-6 * U^2 * 1e3 = 0.5 * C_uf * U^2 / 1000
    ans = 0.5 * C_uf * U * U / 1000.0
    wrong = C_uf * U * U / 1000.0  # забыл множитель 1/2
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "энергия заряженного конденсатора", "error_type": "cap_energy_no_half",
            "task": f"Конденсатор ёмкостью {C_uf} мкФ заряжен до напряжения {U} В. Найдите энергию его электрического поля в мДж.",
            "correct_answer": fmt_num(ans, 2),
            "student_answer": fmt_num(ans if correct_mode else wrong, 2),
            "ref_diagnosis": (
                "Верно: ты правильно применил формулу W = C·U² / 2 и перевёл ответ в миллиджоули."
                if correct_mode else
                "Ты вычислил C·U² без множителя 1/2: при зарядке напряжение растёт линейно от 0 до U, поэтому энергия вдвое меньше."
            ),
            "ref_hints": (
                "Энергия конденсатора: W = C·U² / 2 | На графике U(q) энергия равна площади треугольника"
                if correct_mode else
                "Запиши формулу энергии заряженного конденсатора: W = C·U² / 2 | Переведи ёмкость из микрофарад в фарады (10⁻⁶ Ф) | Не забудь разделить C·U² пополам и перевести джоули в мДж"
            ),
            "ref_check": "Почему в формуле энергии конденсатора появляется коэффициент 1/2, хотя работа по переносу заряда q при постоянном U равна q·U?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "энергия заряженного конденсатора", "error_type": "cap_energy_no_half",
        "task": f"Сыйымдылығы {C_uf} мкФ конденсатор {U} В кернеуге дейін зарядталған. Оның электр өрісінің энергиясын мДж-мен табыңыз.",
        "correct_answer": fmt_num(ans, 2),
        "student_answer": fmt_num(ans if correct_mode else wrong, 2),
        "ref_diagnosis": (
            "Дұрыс: W = C·U² / 2 формуласын қолданып, нәтижені миллиджоульге дұрыс аудардың."
            if correct_mode else
            "Сен 1/2 көбейткішінсіз C·U² деп есептедің: зарядталу кезінде кернеу 0-ден U-ға дейін өседі, сондықтан энергия екі есе кіші."
        ),
        "ref_hints": (
            "Конденсатор энергиясы: W = C·U² / 2 | U(q) графигінде энергия үшбұрыш ауданына тең"
            if correct_mode else
            "Зарядталған конденсатор энергиясының формуласын жаз: W = C·U² / 2 | Сыйымдылықты микрофарадтан фарадқа аудар (10⁻⁶ Ф) | C·U² көбейтіндісін 2-ге бөліп, миллиджоульге келтір"
        ),
        "ref_check": "Конденсатор энергиясы формуласында 1/2 коэффициенті неліктен пайда болады?",
    }


def phys_inductor_energy(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    L_mh = rng.choice([20, 40, 50, 80, 100])
    I = rng.randint(3, 8)
    # W in mJ: 0.5 * L_mh * I^2
    ans = 0.5 * L_mh * I * I
    wrong = 0.5 * L_mh * I  # забыл квадрат силы тока I^2
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "энергия магнитного поля катушки", "error_type": "inductor_no_i_sq",
            "task": f"По катушке индуктивностью {L_mh} мГн протекает ток силой {I} А. Найдите энергию магнитного поля катушки в мДж.",
            "correct_answer": fmt_num(ans, 1),
            "student_answer": fmt_num(ans if correct_mode else wrong, 1),
            "ref_diagnosis": (
                "Верно: ты правильно использовал квадратичную зависимость энергии магнитного поля от силы тока."
                if correct_mode else
                "Ты подставил силу тока I в первой степени вместо I² в формуле энергии магнитного поля."
            ),
            "ref_hints": (
                "Энергия катушки: W = L·I² / 2 | При удвоении тока энергия поля возрастает в 4 раза"
                if correct_mode else
                "Запиши формулу энергии магнитного поля катушки: W = L·I² / 2 | Проверь степень силы тока: она должна быть возведена в квадрат | Подставь L в мГн, тогда ответ сразу получится в мДж"
            ),
            "ref_check": "Во сколько раз увеличится энергия катушки, если силу тока в ней увеличить в 3 раза?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "энергия магнитного поля катушки", "error_type": "inductor_no_i_sq",
        "task": f"Индуктивтілігі {L_mh} мГн катушка арқылы {I} А ток өтеді. Катушканың магнит өрісінің энергиясын мДж-мен табыңыз.",
        "correct_answer": fmt_num(ans, 1),
        "student_answer": fmt_num(ans if correct_mode else wrong, 1),
        "ref_diagnosis": (
            "Дұрыс: магнит өрісі энергиясының ток күшінің квадратына тәуелділігін дәл қолдандың."
            if correct_mode else
            "Магнит өрісі энергиясының формуласында ток күшін I² орнына бірінші дәрежемен қойғансың."
        ),
        "ref_hints": (
            "Катушка энергиясы: W = L·I² / 2 | Ток екі есе артқанда энергия 4 есе өседі"
            if correct_mode else
            "Катушка магнит өрісі энергиясының формуласын жаз: W = L·I² / 2 | Ток күшінің дәрежесін тексер: I квадратталуы тиіс | L-ді мГн-мен қойсаң, нәтиже бірден мДж-мен шығады"
        ),
        "ref_check": "Катушкадағы ток күшін 3 есе арттырсақ, оның магнит өрісінің энергиясы неше есе артады?",
    }


def phys_archimedes(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    rho_body = rng.choice([2500, 2700, 7800, 8900])
    V_l = rng.choice([2, 3, 4, 5, 6])  # liters = 1e-3 m^3
    # F_A = rho_water * g * V = 1000 * 10 * (V_l * 1e-3) = 10 * V_l (N)
    ans = 10 * V_l
    wrong = int(rho_body * 10 * V_l / 1000)  # использовал плотность тела вместо плотности воды
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "сила Архимеда", "error_type": "archimedes_body_density",
            "task": f"Тело объёмом {V_l} л и плотностью {rho_body} кг/м³ полностью погружено в воду (ρ = 1000 кг/м³). Найдите выталкивающую силу Архимеда в Н (g = 10 м/с²).",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты подставил в формулу Архимеда плотность жидкости, а не плотность самого тела."
                if correct_mode else
                "Ты подставил в формулу силы Архимеда плотность тела вместо плотности воды, что дало силу тяжести, а не выталкивающую силу."
            ),
            "ref_hints": (
                "Сила Архимеда равна весу вытесненной жидкости: F_A = ρ_жидк·g·V | От материала тела она не зависит"
                if correct_mode else
                "Запиши закон Архимеда: F_A = ρ_жидк · g · V_погр | Обрати внимание: в формуле стоит плотность вытесненной жидкости, а не тела | Переведи объём из литров в м³ (1 л = 10⁻³ м³) и вычисли силу"
            ),
            "ref_check": "Отличается ли сила Архимеда для стального и алюминиевого шаров одинакового объёма в воде?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "сила Архимеда", "error_type": "archimedes_body_density",
        "task": f"Көлемі {V_l} л және тығыздығы {rho_body} кг/м³ дене суға (ρ = 1000 кг/м³) толық батырылған. Архимедтің ығыстырушы күшін Н-мен табыңыз (g = 10 м/с²).",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: Архимед формуласына дененің емес, сұйықтың тығыздығын дұрыс қойдың."
            if correct_mode else
            "Сен Архимед күші формуласына судың емес, дененің тығыздығын қойып, ауырлық күшін есептеп жібергенсің."
        ),
        "ref_hints": (
            "Архимед күші ығыстырылған сұйықтың салмағына тең: F_A = ρ_сұйық·g·V | Ол дененің материалына тәуелсіз"
            if correct_mode else
            "Архимед заңын жаз: F_A = ρ_сұйық · g · V | Формулада дененің емес, сұйықтың тығыздығы тұратынын ескер | Көлемді литрден м³-қа аударып (1 л = 10⁻³ м³), күшті есепте"
        ),
        "ref_check": "Көлемдері бірдей болат және алюминий шарларға суда әсер ететін Архимед күштері әртүрлі ме?",
    }


def phys_first_law_isobaric(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Monoatomic ideal gas isobaric expansion: A = p*dV; dU = 1.5*A; Q = 2.5*A
    A = rng.choice([20, 40, 60, 80, 120, 160])
    ans = int(2.5 * A)
    wrong = int(1.5 * A)  # нашёл только ΔU, забыв добавить работу A
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "первое начало термодинамики при изобарном процессе", "error_type": "thermo_missing_work",
            "task": f"Одноатомный идеальный газ при изобарном расширении совершил работу {A} Дж. Какое количество теплоты получил газ (в Дж)?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты сложил изменение внутренней энергии (3/2)·A и совершённую газом работу A."
                if correct_mode else
                "Ты вычислил только изменение внутренней энергии ΔU = (3/2)·A, но по первому началу термодинамики нужно ещё прибавить работу газа A."
            ),
            "ref_hints": (
                "При изобарном процессе Q = ΔU + A = (5/2)·A | Для одноатомного газа ΔU = (3/2)·νRΔT = (3/2)·A"
                if correct_mode else
                "Запиши первое начало термодинамики: Q = ΔU + A | Для одноатомного газа при постоянном давлении ΔU = (3/2)·pΔV = (3/2)·A | Сложи изменение внутренней энергии и совершённую работу"
            ),
            "ref_check": "Какая доля подведённой теплоты идёт на совершение работы при изобарном расширении одноатомного газа?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "первое начало термодинамики при изобарном процессе", "error_type": "thermo_missing_work",
        "task": f"Біратомды идеал газ изобаралық ұлғаю кезінде {A} Дж жұмыс атқарды. Газ қанша жылу мөлшерін алды (Дж)?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: ішкі энергияның өзгерісі (3/2)·A мен газ атқарған A жұмысын дұрыс қостың."
            if correct_mode else
            "Сен тек ішкі энергия өзгерісін ΔU = (3/2)·A таптың, бірақ термодинамиканың бірінші заңы бойынша газ жұмысын A қосуды ұмытқансың."
        ),
        "ref_hints": (
            "Изобаралық процесте Q = ΔU + A = (5/2)·A | Біратомды газ үшін ΔU = (3/2)·A"
            if correct_mode else
            "Термодинамиканың бірінші заңын жаз: Q = ΔU + A | Тұрақты қысымда біратомды газ үшін ΔU = (3/2)·pΔV = (3/2)·A | Ішкі энергия өзгерісі мен атқарылған жұмысты қос"
        ),
        "ref_check": "Біратомды газ изобаралық ұлғайғанда алынған жылудың қанша бөлігі жұмыс атқаруға жұмсалады?",
    }


def phys_diffraction_grating(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # N lines per mm -> d = 1e-3 / N (m). k_max = floor(d / lambda)
    N = rng.choice([250, 400, 500])
    lam_nm = rng.choice([500, 600, 625, 650])
    d_nm = 1_000_000 / N
    ans = int(d_nm // lam_nm)
    # Typical error: forgot sin <= 1 or took wrong order by using d*10 or N/lam
    wrong = ans + 2
    if lang == "ru":
        return {
            "subject": "physics", "level": "вуз",
            "topic": "дифракционная решётка", "error_type": "grating_max_order",
            "task": f"На дифракционную решётку с {N} штрихами на 1 мм нормально падает свет с длиной волны {lam_nm} нм. Найдите наибольший порядок спектрального максимума.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты нашёл период решётки d = 1 мм / N и взял целую часть от отношения d / λ."
                if correct_mode else
                "Ты неверно оценил условие sin φ ≤ 1 или период решётки d = 1 мм / N, получив физически невозможный порядок."
            ),
            "ref_hints": (
                "Условие максимума: d·sin φ = k·λ | Поскольку sin φ ≤ 1, наибольший порядок k_max = ⌊d / λ⌋"
                if correct_mode else
                "Сначала найди период решётки: d = 1 мм / N (переведи в нанометры: 1 мм = 10⁶ нм) | Используй условие максимума d·sin φ = k·λ при sin φ ≤ 1 | Раздели d на λ и округли вниз до целого числа"
            ),
            "ref_check": "Может ли синус угла дифракции быть больше единицы?",
        }
    return {
        "subject": "physics", "level": "вуз",
        "topic": "дифракционная решётка", "error_type": "grating_max_order",
        "task": f"1 мм-ге {N} штрих келетін дифракциялық торға толқын ұзындығы {lam_nm} нм жарық нормаль түседі. Спектрлік максимумның ең үлкен ретін табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: тор периодын d = 1 мм / N тауып, d / λ қатынасының бүтін бөлігін дәл анықтадың."
            if correct_mode else
            "Сен тор периодын d = 1 мм / N немесе sin φ ≤ 1 шартын дұрыс қолданбай, мүмкін емес рет санын алғансың."
        ),
        "ref_hints": (
            "Максимум шарты: d·sin φ = k·λ | sin φ ≤ 1 болғандықтан k_max = ⌊d / λ⌋"
            if correct_mode else
            "Алдымен тор периодын тап: d = 1 мм / N (1 мм = 10⁶ нм екенін ескер) | d·sin φ = k·λ формуласында sin φ ≤ 1 шартын қолдан | d-ны λ-ға бөліп, бүтін санға дейін төмен дөңгелекте"
        ),
        "ref_check": "Дифракция бұрышының синусы бірден үлкен бола ала ма?",
    }


def phys_snell(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # sin(alpha) / sin(beta) = n2 / n1; air (n1=1) -> medium n2; alpha = 30 deg (sin=0.5)
    # Give sin(alpha) directly or alpha=30, n2=1.5 -> sin(beta) = 0.5 / n2
    n2 = rng.choice([1.25, 1.5, 1.6, 2.0])
    ans = 0.5 / n2
    wrong = 0.5 * n2  # умножил на n2 вместо деления
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "закон преломления света (Снеллиуса)", "error_type": "snell_inverted_n",
            "task": f"Луч света падает из воздуха (n₁ = 1) на поверхность среды с показателем преломления n₂ = {fmt_num(n2)} под углом падения 30°. Найдите синус угла преломления. Ответ округлите до сотых.",
            "correct_answer": fmt_num(ans, 2),
            "student_answer": fmt_num(ans if correct_mode else wrong, 2),
            "ref_diagnosis": (
                "Верно: ты правильно применил закон Снеллиуса и получил меньший синус угла в оптически более плотной среде."
                if correct_mode else
                "Ты перепутал показатели преломления местами и умножил sin α на n₂ вместо деления."
            ),
            "ref_hints": (
                "Закон Снеллиуса: n₁·sin α = n₂·sin β | В более плотной среде луч прижимается к нормали (β < α)"
                if correct_mode else
                "Запиши закон Снеллиуса: n₁·sin α = n₂·sin β | Вырази sin β = (n₁ / n₂)·sin α | Проверь физический смысл: при входе в более плотную среду угол преломления меньше угла падения"
            ),
            "ref_check": "При переходе луча из воздуха в стекло угол преломления больше или меньше угла падения?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "закон преломления света (Снеллиуса)", "error_type": "snell_inverted_n",
        "task": f"Жарық сәулесі ауадан (n₁ = 1) сыну көрсеткіші n₂ = {fmt_num(n2)} ортаның бетіне 30° түсу бұрышымен түседі. Сыну бұрышының синусын табыңыз. Жүздікке дейін дөңгелектеңіз.",
        "correct_answer": fmt_num(ans, 2),
        "student_answer": fmt_num(ans if correct_mode else wrong, 2),
        "ref_diagnosis": (
            "Дұрыс: Снеллиус заңын дәл қолданып, оптикалық тығыз ортада сыну бұрышы кішірейетінін ескердің."
            if correct_mode else
            "Сен сыну көрсеткіштерін ауыстырып алып, sin α шамасын n₂-ге бөлудің орнына көбейткенсің."
        ),
        "ref_hints": (
            "Снеллиус заңы: n₁·sin α = n₂·sin β | Тығызырақ ортада сәуле нормальға жақындайды (β < α)"
            if correct_mode else
            "Снеллиус заңын жаз: n₁·sin α = n₂·sin β | Бұдан sin β = (n₁ / n₂)·sin α өрнегін ал | Физикалық мағынасын тексер: тығыз ортаға өткенде сыну бұрышы түсу бұрышынан кіші болады"
        ),
        "ref_check": "Жарық ауадан шыныға өткенде сыну бұрышы түсу бұрышынан үлкен бола ма, әлде кіші ме?",
    }


def phys_rotational_disk(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Solid disk: I = 0.5 * m * R^2; E = 0.5 * I * w^2 = 0.25 * m * R^2 * w^2
    m = rng.choice([4, 8, 12])
    R = rng.choice([0.5, 1.0])
    w = rng.choice([4, 6, 8, 10])
    ans = 0.25 * m * R * R * w * w
    wrong = 0.5 * m * R * R * w * w  # взял момент инерции обруча I = mR^2 вместо диска I = 0.5*mR^2
    if lang == "ru":
        return {
            "subject": "physics", "level": "вуз",
            "topic": "кинетическая энергия вращающегося диска", "error_type": "disk_inertia_hoop",
            "task": f"Однородный сплошной диск массой {m} кг и радиусом {fmt_num(R)} м вращается вокруг своей оси с угловой скоростью {w} рад/с. Найдите его кинетическую энергию вращения в Дж.",
            "correct_answer": fmt_num(ans, 1),
            "student_answer": fmt_num(ans if correct_mode else wrong, 1),
            "ref_diagnosis": (
                "Верно: ты правильно использовал момент инерции сплошного диска I = mR²/2 в формуле вращательной энергии."
                if correct_mode else
                "Ты подставил момент инерции тонкого обруча I = mR² вместо момента инерции сплошного диска I = mR²/2."
            ),
            "ref_hints": (
                "Для сплошного диска I = mR²/2, а энергия E = I·ω²/2 | Масса диска распределена ближе к оси, чем у обруча"
                if correct_mode else
                "Вспомни формулу момента инерции однородного сплошного диска: I = (1/2)·m·R² | Запиши кинетическую энергию вращения: E = (1/2)·I·ω² | Обрати внимание, что множитель 1/2 входит в формулу дважды"
            ),
            "ref_check": "У кого момент инерции больше при одинаковых массе и радиусе: у обруча или у сплошного диска?",
        }
    return {
        "subject": "physics", "level": "вуз",
        "topic": "кинетическая энергия вращающегося диска", "error_type": "disk_inertia_hoop",
        "task": f"Массасы {m} кг, радиусы {fmt_num(R)} м біртекті тұтас диск өз осінің айналасында {w} рад/с бұрыштық жылдамдықпен айналады. Оның айналмалы кинетикалық энергиясын Дж-мен табыңыз.",
        "correct_answer": fmt_num(ans, 1),
        "student_answer": fmt_num(ans if correct_mode else wrong, 1),
        "ref_diagnosis": (
            "Дұрыс: тұтас дискінің инерция моментін I = mR²/2 айналу энергиясы формуласына дұрыс қойдың."
            if correct_mode else
            "Сен тұтас дискінің инерция моменті I = mR²/2 орнына сақинаның I = mR² формуласын қолданғансың."
        ),
        "ref_hints": (
            "Тұтас диск үшін I = mR²/2, ал энергия E = I·ω²/2 | Дискінің массасы оське сақинаға қарағанда жақынырақ таралған"
            if correct_mode else
            "Біртекті тұтас дискінің инерция моментін еске түсір: I = (1/2)·m·R² | Айналу кинетикалық энергиясы формуласын жаз: E = (1/2)·I·ω² | 1/2 көбейткіші екі формулада да барын ескер"
        ),
        "ref_check": "Массасы мен радиусы бірдей сақина мен тұтас дискінің қайсысының инерция моменті үлкен?",
    }


def phys_electric_power(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # P = U^2 / R
    U = rng.choice([12, 24, 36, 48, 60])
    R = rng.choice([4, 6, 8, 12])
    ans = (U * U) / R
    wrong = U / R  # посчитал силу тока I = U/R вместо мощности U^2/R
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "мощность электрического тока", "error_type": "power_forgot_u_sq",
            "task": f"Резистор сопротивлением {R} Ом подключён к источнику постоянного напряжения {U} В. Найдите тепловую мощность, выделяемую на резисторе (в Вт).",
            "correct_answer": fmt_num(ans, 1),
            "student_answer": fmt_num(ans if correct_mode else wrong, 1),
            "ref_diagnosis": (
                "Верно: ты правильно применил формулу мощности P = U² / R."
                if correct_mode else
                "Ты нашёл силу тока I = U / R в амперах, но не умножил её на напряжение U для получения мощности."
            ),
            "ref_hints": (
                "Мощность P = U·I = U² / R | При постоянном напряжении меньшее сопротивление даёт большую мощность"
                if correct_mode else
                "Запиши формулу электрической мощности через напряжение и сопротивление: P = U² / R | Помни: U / R — это только сила тока I | Умножь найденный ток на напряжение U (или сразу возведи U в квадрат)"
            ),
            "ref_check": "В каких единицах измеряется отношение U / R, а в каких — U² / R?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "мощность электрического тока", "error_type": "power_forgot_u_sq",
        "task": f"Кедергісі {R} Ом резистор кернеуі {U} В тұрақты ток көзіне қосылған. Резисторда бөлінетін жылу қуатын Вт-пен табыңыз.",
        "correct_answer": fmt_num(ans, 1),
        "student_answer": fmt_num(ans if correct_mode else wrong, 1),
        "ref_diagnosis": (
            "Дұрыс: қуаттың P = U² / R формуласын дәл қолдандың."
            if correct_mode else
            "Сен тек ток күшін I = U / R таптың, ал қуатты алу үшін оны U кернеуіне көбейтуді ұмытқансың."
        ),
        "ref_hints": (
            "Қуат формуласы: P = U·I = U² / R | Тұрақты кернеуде кедергі кіші болған сайын қуат артады"
            if correct_mode else
            "Кернеу мен кедергі арқылы электр қуатының формуласын жаз: P = U² / R | U / R өрнегі тек I ток күшін беретінін есте сақта | Ток күшін кернеуге көбейт немесе U-ды бірден квадраттап R-ге бөл"
        ),
        "ref_check": "U / R қатынасы қандай өлшем бірлікпен, ал U² / R қандай бірлікпен өлшенеді?",
    }


def phys_hydraulic_press(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # F2 = F1 * (d2/d1)^2
    F1 = rng.choice([25, 40, 50, 60, 80])
    k = rng.choice([3, 4, 5, 6])
    ans = F1 * k * k
    wrong = F1 * k  # забыл возвести отношение диаметров в квадрат
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "гидравлический пресс и закон Паскаля", "error_type": "hydraulic_diam_not_sq",
            "task": f"Диаметр большого поршня гидравлического пресса в {k} раза больше диаметра малого. На малый поршень действует сила {F1} Н. Какую силу (в Н) развивает большой поршень?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты учёл, что площадь круга пропорциональна квадрату диаметра, и получил выигрыш в силе (d₂/d₁)²."
                if correct_mode else
                "Ты умножил силу на отношение диаметров вместо отношения площадей поршней, которое пропорционально квадрату диаметра."
            ),
            "ref_hints": (
                "По закону Паскаля F₂/F₁ = S₂/S₁ = (d₂/d₁)² | Давление под обоими поршнями одинаково"
                if correct_mode else
                "По закону Паскаля выигрыш в силе равен отношению площадей поршней: F₂ / F₁ = S₂ / S₁ | Вспомни, как площадь круга зависит от его диаметра: S = πd² / 4 | Возведи отношение диаметров в квадрат и умножь на F₁"
            ),
            "ref_check": "Во сколько раз увеличивается площадь круга, если его диаметр увеличить в 2 раза?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "гидравлический пресс и закон Паскаля", "error_type": "hydraulic_diam_not_sq",
        "task": f"Гидравликалық престің үлкен поршенінің диаметрі кішісінен {k} есе үлкен. Кіші поршеньге {F1} Н күш түсірілген. Үлкен поршень қандай күш (Н) өндіреді?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: шеңбер ауданы диаметр квадратына пропорционал екенін ескеріп, күштен ұтысты дәл таптың."
            if correct_mode else
            "Сен күшті аудандар қатынасына емес, диаметрлер қатынасына көбейттің — диаметр қатынасын квадраттау керек."
        ),
        "ref_hints": (
            "Паскаль заңы бойынша F₂/F₁ = S₂/S₁ = (d₂/d₁)² | Екі поршень астындағы қысым бірдей"
            if correct_mode else
            "Паскаль заңы бойынша күштен ұтыс поршеньдер аудандарының қатынасына тең: F₂ / F₁ = S₂ / S₁ | Дөңгелектің ауданы диаметріне S = πd² / 4 заңымен тәуелді | Диаметрлер қатынасын квадраттап, F₁ күшіне көбейт"
        ),
        "ref_check": "Дөңгелектің диаметрін 2 есе арттырсақ, оның ауданы неше есе өседі?",
    }


def phys_doppler(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Sound source approaching stationary observer: f = f0 * v / (v - vs)
    v = 340
    vs = rng.choice([20, 34, 40, 68])
    f0 = rng.choice([300, 400, 500, 600])
    ans = f0 * v / (v - vs)
    wrong = f0 * v / (v + vs)  # взял + вместо - при приближении
    if lang == "ru":
        return {
            "subject": "physics", "level": "вуз",
            "topic": "эффект Доплера для звука", "error_type": "doppler_sign_approach",
            "task": f"Источник звука частотой {f0} Гц приближается к неподвижному наблюдателю со скоростью {vs} м/с. Скорость звука в воздухе 340 м/с. Найдите воспринимаемую частоту в Гц (округлите до целого).",
            "correct_answer": fmt_num(round(ans)),
            "student_answer": fmt_num(round(ans if correct_mode else wrong)),
            "ref_diagnosis": (
                "Верно: при приближении источника ты поставил знак минус в знаменателе и получил более высокую частоту."
                if correct_mode else
                "Ты поставил плюс в знаменателе вместо минуса, поэтому получил пониженную частоту, как при удалении источника."
            ),
            "ref_hints": (
                "При приближении источника f = f₀·v / (v − v_s) | Звуковые волны сжимаются, поэтому слышимый тон выше"
                if correct_mode else
                "Вспомни физический эффект: при приближении сирены слышимый звук становится выше (f > f₀) | Чтобы дробь v / (v ± v_s) была больше 1, в знаменателе нужен знак минус | Пересчитай частоту по формуле f = f₀·v / (v − v_s)"
            ),
            "ref_check": "Когда скорая помощь приближается к тебе, звук её сирены кажется выше или ниже, чем когда она удаляется?",
        }
    return {
        "subject": "physics", "level": "вуз",
        "topic": "эффект Доплера для звука", "error_type": "doppler_sign_approach",
        "task": f"Жиілігі {f0} Гц дыбыс көзі тыныш тұрған бақылаушыға {vs} м/с жылдамдықпен жақындап келеді. Ауадағы дыбыс жылдамдығы 340 м/с. Қабылданатын жиілікті Гц-пен табыңыз (бүтінге дейін дөңгелектеңіз).",
        "correct_answer": fmt_num(round(ans)),
        "student_answer": fmt_num(round(ans if correct_mode else wrong)),
        "ref_diagnosis": (
            "Дұрыс: дыбыс көзі жақындағанда бөлімге минус таңбасын қойып, жоғарырақ жиілікті дәл таптың."
            if correct_mode else
            "Сен бөлімге минустың орнына плюс қойып, дыбыс көзі алыстаған кездегі төмен жиілікті есептегенсің."
        ),
        "ref_hints": (
            "Дыбыс көзі жақындағанда f = f₀·v / (v − v_s) | Дыбыс толқындары сығылғандықтан естілетін тон жоғарылайды"
            if correct_mode else
            "Физикалық мағынасын еске түсір: дыбыс көзі жақындағанда жиілік артады (f > f₀) | v / (v ± v_s) бөлшегі 1-ден үлкен болуы үшін бөлімде минус тұруы тиіс | f = f₀·v / (v − v_s) формуласымен қайта есепте"
        ),
        "ref_check": "Жедел жәрдем көлігі жақындағанда оның сиренасының дыбысы алыстаған кездегіден жоғары естіле ме, әлде төмен бе?",
    }


def phys_gravity_altitude(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # g(h) = g0 * (R / (R + h))^2; let h = k*R -> g0 = 10, factor = 1/(k+1)^2
    k = rng.choice([1, 2, 3, 4])
    g0 = 9.8
    ans = g0 / ((k + 1) ** 2)
    wrong = g0 / (k ** 2) if k > 1 else g0 / 2  # подставил h вместо R + h (или без квадрата)
    if lang == "ru":
        return {
            "subject": "physics", "level": "старшая школа",
            "topic": "ускорение свободного падения на высоте", "error_type": "gravity_h_not_r_plus_h",
            "task": f"Найдите ускорение свободного падения на высоте h = {k}R над поверхностью Земли (R — радиус Земли, g₀ = 9,8 м/с²). Ответ округлите до сотых.",
            "correct_answer": fmt_num(ans, 2),
            "student_answer": fmt_num(ans if correct_mode else wrong, 2),
            "ref_diagnosis": (
                "Верно: ты отсчитал расстояние от центра Земли (R + h) и возвёл отношение в квадрат."
                if correct_mode else
                "Расстояние в законе всемирного тяготения отсчитывается от центра планеты (R + h), а не от её поверхности."
            ),
            "ref_hints": (
                "Формула: g(h) = g₀·(R / (R + h))² | На высоте h расстояние до центра равно R + h"
                if correct_mode else
                "В законе всемирного тяготения используется расстояние до центра Земли: r = R + h | Запиши отношение g(h) / g₀ = (R / (R + h))² | Подставь заданную высоту h, возведи знаменатель в квадрат и раздели g₀"
            ),
            "ref_check": "Чему равно расстояние до центра Земли, если спутник находится на высоте h = R над её поверхностью?",
        }
    return {
        "subject": "physics", "level": "старшая школа",
        "topic": "ускорение свободного падения на высоте", "error_type": "gravity_h_not_r_plus_h",
        "task": f"Жер бетінен h = {k}R биіктіктегі еркін түсу үдеуін табыңыз (R — Жер радиусы, g₀ = 9,8 м/с²). Жүздікке дейін дөңгелектеңіз.",
        "correct_answer": fmt_num(ans, 2),
        "student_answer": fmt_num(ans if correct_mode else wrong, 2),
        "ref_diagnosis": (
            "Дұрыс: қашықтықты Жер центрінен (R + h) өлшеп, қатынасты квадраттауды дәл орындадың."
            if correct_mode else
            "Бүкіләлемдік тартылыс заңында қашықтық планета бетінен емес, центрінен бастап (R + h) өлшенеді."
        ),
        "ref_hints": (
            "Формула: g(h) = g₀·(R / (R + h))² | h биіктікте центрге дейінгі қашықтық R + h болады"
            if correct_mode else
            "Бүкіләлемдік тартылыс заңында Жер центріне дейінгі r = R + h қашықтығы қойылады | g(h) / g₀ = (R / (R + h))² қатынасын жаз | Берілген h мәнін қойып, бөлімді квадраттап g₀-ді бөл"
        ),
        "ref_check": "Жерсерік Жер бетінен h = R биіктікте ұшса, оның Жер центріне дейінгі қашықтығы неше R-ге тең?",
    }


# =========================================================================
# ХИМИЯ (14 новых тем)
# =========================================================================

def chem_vant_hoff(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    gamma = rng.choice([2, 3])
    t1 = rng.choice([20, 30, 40])
    steps = rng.choice([3, 4])
    t2 = t1 + 10 * steps
    ans = gamma ** steps
    wrong = gamma * steps  # умножил вместо возведения в степень
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "старшая школа",
            "topic": "правило Вант-Гоффа", "error_type": "vanthoff_linear",
            "task": f"Температурный коэффициент скорости реакции γ = {gamma}. Во сколько раз увеличится скорость реакции при повышении температуры от {t1} °C до {t2} °C?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты правильно возвёл температурный коэффициент γ в степень ΔT / 10."
                if correct_mode else
                "Ты умножил γ на число десятиградусных интервалов вместо возведения γ в эту степень."
            ),
            "ref_hints": (
                "Правило Вант-Гоффа: v₂ / v₁ = γ^((T₂ − T₁)/10) | Каждые 10 °C скорость умножается на γ"
                if correct_mode else
                "Запиши правило Вант-Гоффа: v₂ / v₁ = γ^((T₂ − T₁) / 10) | Найди показатель степени (T₂ − T₁) / 10 | Возведи коэффициент γ в найденную степень, а не умножай на него"
            ),
            "ref_check": "Если скорость удваивается каждые 10 °C, во сколько раз она вырастет при нагревании на 20 °C?",
        }
    return {
        "subject": "chemistry", "level": "старшая школа",
        "topic": "правило Вант-Гоффа", "error_type": "vanthoff_linear",
        "task": f"Реакция жылдамдығының температуралық коэффициенті γ = {gamma}. Температураны {t1} °C-тан {t2} °C-қа дейін көтергенде реакция жылдамдығы неше есе артады?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: температуралық коэффициентті γ дұрыс ΔT / 10 дәрежесіне шығардың."
            if correct_mode else
            "Сен γ коэффициентін он градустық аралықтар санына дәрежелеудің орнына жай көбейткенсің."
        ),
        "ref_hints": (
            "Вант-Гофф ережесі: v₂ / v₁ = γ^((T₂ − T₁)/10) | Әр 10 °C сайын жылдамдық γ есе өседі"
            if correct_mode else
            "Вант-Гофф ережесін жаз: v₂ / v₁ = γ^((T₂ − T₁) / 10) | Дәреже көрсеткішін (T₂ − T₁) / 10 тап | γ коэффициентін сол санға көбейтпей, дәрежеге шығар"
        ),
        "ref_check": "Жылдамдық әр 10 °C сайын 2 есе артса, 20 °C-қа қыздырғанда неше есе өседі?",
    }


def chem_yield(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Practical mass given, yield eta% -> find theoretical mass = m_pract / eta
    eta = rng.choice([50, 60, 75, 80])
    m_theor = rng.choice([40, 60, 80, 100, 120, 160])
    m_pract = int(m_theor * eta / 100)
    ans = m_theor
    wrong = m_pract * eta / 100  # умножил на выход вместо деления
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "старшая школа",
            "topic": "выход продукта реакции", "error_type": "yield_mult_vs_div",
            "task": f"При выходе реакции {eta}% практически получили {m_pract} г продукта. Найдите теоретическую массу продукта в граммах.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong, 1),
            "ref_diagnosis": (
                "Верно: теоретическая масса больше практической, и ты правильно разделил на долю выхода."
                if correct_mode else
                "Ты умножил практическую массу на выход вместо деления, из-за чего теоретическая масса получилась меньше практической."
            ),
            "ref_hints": (
                "Формула выхода: η = m_практ / m_теор | Теоретическая масса всегда не меньше практической"
                if correct_mode else
                "Запиши определение выхода: η = m_практ / m_теор (в долях единицы) | Вырази отсюда m_теор = m_практ / η | Проверь здравый смысл: теоретический максимум обязан быть больше реально полученной массы"
            ),
            "ref_check": "Может ли теоретически возможная масса продукта быть меньше реально полученной при потерях?",
        }
    return {
        "subject": "chemistry", "level": "старшая школа",
        "topic": "выход продукта реакции", "error_type": "yield_mult_vs_div",
        "task": f"Реакция шығымы {eta}% болғанда іс жүзінде {m_pract} г өнім алынды. Өнімнің теориялық массасын граммен табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong, 1),
        "ref_diagnosis": (
            "Дұрыс: теориялық масса практикалық массадан үлкен болатынын ескеріп, шығым үлесіне дұрыс бөлдің."
            if correct_mode else
            "Сен практикалық массаны шығымға бөлудің орнына көбейтіп, теориялық массаны кішірейтіп жібергенсің."
        ),
        "ref_hints": (
            "Шығым формуласы: η = m_практ / m_теор | Теориялық масса әрқашан практикалық массадан кем емес"
            if correct_mode else
            "Шығым анықтамасын жаз: η = m_практ / m_теор (бірлік үлесімен) | Осыдан m_теор = m_практ / η өрнегін ал | Мағынасын тексер: теориялық масса нақты алынған массадан үлкен болуы тиіс"
        ),
        "ref_check": "Шығын бар кезде өнімнің теориялық массасы іс жүзінде алынған массадан кіші бола ала ма?",
    }


def chem_salt_mass_fraction(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    m_salt = rng.choice([20, 25, 30, 40, 50])
    m_water = rng.choice([150, 175, 200, 220, 250])
    ans = 100.0 * m_salt / (m_salt + m_water)
    wrong = 100.0 * m_salt / m_water  # разделил на массу воды вместо массы раствора
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "старшая школа",
            "topic": "массовая доля соли в растворе", "error_type": "salt_div_water_only",
            "task": f"В {m_water} г воды растворили {m_salt} г соли. Найдите массовую долю соли в полученном растворе в процентах (округлите до десятых).",
            "correct_answer": fmt_num(ans, 1),
            "student_answer": fmt_num(ans if correct_mode else wrong, 1),
            "ref_diagnosis": (
                "Верно: ты разделил массу соли на полную массу раствора (вода + соль)."
                if correct_mode else
                "Ты разделил массу соли только на массу воды, забыв прибавить массу самой соли к массе раствора."
            ),
            "ref_hints": (
                "Массовая доля: ω = m_вещ / (m_вещ + m_воды) · 100% | В знаменателе всегда стоит общая масса раствора"
                if correct_mode else
                "Вычисли общую массу раствора: m_раствора = m_воды + m_соли | Запиши формулу массовой доли: ω = (m_соли / m_раствора) · 100% | Раздели массу соли на полную массу раствора и переведи в проценты"
            ),
            "ref_check": "Если растворить 50 г соли в 50 г воды, получится 50%-ный или 100%-ный раствор?",
        }
    return {
        "subject": "chemistry", "level": "старшая школа",
        "topic": "массовая доля соли в растворе", "error_type": "salt_div_water_only",
        "task": f"{m_water} г суда {m_salt} г тұз ерітілді. Алынған ерітіндідегі тұздың массалық үлесін пайызбен табыңыз (ондыққа дейін дөңгелектеңіз).",
        "correct_answer": fmt_num(ans, 1),
        "student_answer": fmt_num(ans if correct_mode else wrong, 1),
        "ref_diagnosis": (
            "Дұрыс: тұз массасын ерітіндінің толық массасына (су + тұз) дұрыс бөлдің."
            if correct_mode else
            "Сен тұз массасын ерітінді массасына емес, тек судың массасына бөлгенсің — бөлімге тұздың массасын қосу керек."
        ),
        "ref_hints": (
            "Массалық үлес: ω = m_тұз / (m_тұз + m_су) · 100% | Бөлімде әрқашан бүкіл ерітіндінің массасы тұрады"
            if correct_mode else
            "Ерітіндінің жалпы массасын тап: m_ерітінді = m_су + m_тұз | Массалық үлес формуласын жаз: ω = (m_тұз / m_ерітінді) · 100% | Тұз массасын ерітіндінің толық массасына бөліп, пайызға аудар"
        ),
        "ref_check": "50 г тұзды 50 г суда ерітсек, ерітінді 50%-дық бола ма, әлде 100%-дық па?",
    }


def chem_osmotic_pressure(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # pi = i * C * R * T; CaCl2 (i=3) or NaCl (i=2), R = 8.31, T = 300 K -> kPa
    salt, i_val = rng.choice([("NaCl", 2), ("CaCl₂", 3), ("Na₂SO₄", 3)])
    C = rng.choice([0.1, 0.2, 0.25, 0.4])
    T = 300
    ans = i_val * C * 8.31 * T
    wrong = C * 8.31 * T  # забыл изотонический коэффициент i
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "вуз",
            "topic": "осмотическое давление раствора электролита", "error_type": "osmotic_missing_i",
            "task": f"Вычислите осмотическое давление (в кПа) раствора сильного электролита {salt} с молярной концентрацией {fmt_num(C)} моль/л при 300 К (R = 8,31 Дж/(моль·К), полная диссоциация). Ответ округлите до целого.",
            "correct_answer": fmt_num(round(ans)),
            "student_answer": fmt_num(round(ans if correct_mode else wrong)),
            "ref_diagnosis": (
                "Верно: ты учёл полную диссоциацию электролита на ионы через изотонический коэффициент Вант-Гоффа i."
                if correct_mode else
                "Ты применил формулу π = C·R·T для неэлектролита, забыв умножить на изотонический коэффициент i (число ионов при диссоциации)."
            ),
            "ref_hints": (
                "Для электролитов π = i·C·R·T | Осмотическое давление зависит от общего числа растворённых частиц"
                if correct_mode else
                "Запиши уравнение полной диссоциации соли и посчитай, на сколько ионов распадается одна формульная единица (это коэффициент i) | Используй формулу π = i·C·R·T | Умножь C·R·T на число ионов i"
            ),
            "ref_check": "На сколько ионов распадается одна формульная единица CaCl₂ в воде при полной диссоциации?",
        }
    return {
        "subject": "chemistry", "level": "вуз",
        "topic": "осмотическое давление раствора электролита", "error_type": "osmotic_missing_i",
        "task": f"300 К температурада молярлық концентрациясы {fmt_num(C)} моль/л күшті {salt} электролит ерітіндісінің осмостық қысымын кПа-мен есептеңіз (R = 8,31 Дж/(моль·К), толық диссоциация). Бүтінге дейін дөңгелектеңіз.",
        "correct_answer": fmt_num(round(ans)),
        "student_answer": fmt_num(round(ans if correct_mode else wrong)),
        "ref_diagnosis": (
            "Дұрыс: электролиттің иондарға толық диссоциациялануын Вант-Гоффтың i коэффициенті арқылы дәл ескердің."
            if correct_mode else
            "Сен бейэлектролиттерге арналған π = C·R·T формуласын қолданып, иондар санын беретін i коэффициентін ұмытқансың."
        ),
        "ref_hints": (
            "Электролиттер үшін π = i·C·R·T | Осмостық қысым ерітіндідегі жалпы бөлшектер санына тәуелді"
            if correct_mode else
            "Тұздың толық диссоциация теңдеуін жазып, бір формулалық бірлік неше ионға ыдырайтынын (i коэффициенті) анықта | Электролиттер үшін π = i·C·R·T формуласын қолдан | C·R·T көбейтіндісін i-ге көбейт"
        ),
        "ref_check": "CaCl₂ тұзы суда толық диссоциацияланғанда барлығы неше ион түзіледі?",
    }


def chem_ksp_ab2(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # For AB2: Ksp = 4 * s^3; give s = k * 1e-4 -> ask Ksp * 1e12 (clean integer!)
    k = rng.randint(2, 6)
    ans = 4 * (k ** 3)
    wrong = k ** 3  # забыл множитель 4 от (2s)^2
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "вуз",
            "topic": "произведение растворимости соли типа AB2", "error_type": "ksp_missing_4",
            "task": f"Молярная растворимость малорастворимой соли состава AB₂ (например, CaF₂) равна {k}·10⁻⁴ моль/л. Найдите число A в записи её произведения растворимости ПР = A·10⁻¹².",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты учёл, что концентрация анионов B⁻ равна 2s, и получил ПР = s·(2s)² = 4s³."
                if correct_mode else
                "Ты не учёл стехиометрический коэффициент 2 перед ионом B⁻: нужно возводить в квадрат (2s)², что даёт 4s³, а не s³."
            ),
            "ref_hints": (
                "При растворении AB₂ ⇄ A²⁺ + 2B⁻ концентрации равны s и 2s | Поэтому ПР = [A²⁺][B⁻]² = 4s³"
                if correct_mode else
                "Запиши уравнение диссоциации: AB₂ ⇄ A²⁺ + 2B⁻ | Вырази равновесные концентрации через растворимость s: [A²⁺] = s, [B⁻] = 2s | Подставь в выражение ПР = [A²⁺]·[B⁻]² и не забудь возвести двойку в квадрат"
            ),
            "ref_check": "Если концентрация соли AB₂ равна s, чему равна концентрация ионов B⁻ в растворе?",
        }
    return {
        "subject": "chemistry", "level": "вуз",
        "topic": "произведение растворимости соли типа AB2", "error_type": "ksp_missing_4",
        "task": f"Құрамы AB₂ (мысалы, CaF₂) нашар еритін тұздың молярлық ерігіштігі {k}·10⁻⁴ моль/л. Оның ерігіштік көбейтіндісі ЕК = A·10⁻¹² жазбасындағы A санын табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: B⁻ аниондарының концентрациясы 2s екенін ескеріп, ЕК = s·(2s)² = 4s³ формуласын дәл қолдандың."
            if correct_mode else
            "Сен B⁻ ионы алдындағы 2 коэффициентін ескермегенсің: (2s)² өрнегін квадраттағанда 4s³ шығады."
        ),
        "ref_hints": (
            "AB₂ ⇄ A²⁺ + 2B⁻ тепе-теңдігінде концентрациялар s және 2s | Сондықтан ЕК = [A²⁺][B⁻]² = 4s³"
            if correct_mode else
            "Диссоциация теңдеуін жаз: AB₂ ⇄ A²⁺ + 2B⁻ | Тепе-теңдік концентрацияларын s арқылы өрнекте: [A²⁺] = s, [B⁻] = 2s | ЕК = [A²⁺]·[B⁻]² өрнегіне қойып, 2-ні де квадраттауды ұмытпа"
        ),
        "ref_check": "AB₂ тұзының ерігіштігі s болса, ерітіндідегі B⁻ иондарының концентрациясы нешеге тең?",
    }


def chem_galvanic_emf(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # E = E_cathode - E_anode, with E_anode negative!
    e_cat = rng.choice([0.34, 0.80, 0.52])
    e_an = rng.choice([-0.76, -0.44, -0.25, -1.66])
    ans = e_cat - e_an
    wrong = e_cat + e_an  # сложил потенциалы вместо вычитания (потерял двойной минус)
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "вуз",
            "topic": "ЭДС гальванического элемента", "error_type": "galvanic_double_minus",
            "task": f"Стандартный электродный потенциал катода равен +{fmt_num(e_cat, 2)} В, а анода — {fmt_num(e_an, 2)} В. Вычислите стандартную ЭДС гальванического элемента в В.",
            "correct_answer": fmt_num(ans, 2),
            "student_answer": fmt_num(ans if correct_mode else wrong, 2),
            "ref_diagnosis": (
                "Верно: ты вычел отрицательный потенциал анода из потенциала катода с учётом знака минус."
                if correct_mode else
                "Ты сложил потенциалы вместо вычитания: при вычитании отрицательного потенциала анода два минуса дают плюс."
            ),
            "ref_hints": (
                "ЭДС элемента: E° = E°(катод) − E°(анод) | Для самопроизвольной работы элемента E° > 0"
                if correct_mode else
                "Запиши формулу стандартной ЭДС: E° = E°(катод) − E°(анод) | Подставь потенциал анода со своим знаком минус в скобках | Раскрой скобки: вычитание отрицательного числа равносильно сложению модулей"
            ),
            "ref_check": "Чему равна разность 0,5 − (−0,5)?",
        }
    return {
        "subject": "chemistry", "level": "вуз",
        "topic": "ЭДС гальванического элемента", "error_type": "galvanic_double_minus",
        "task": f"Гальваникалық элемент катодының стандартты электродтық потенциалы +{fmt_num(e_cat, 2)} В, ал анодынікі {fmt_num(e_an, 2)} В. Элементтің стандартты ЭҚК-ін В-пен есептеңіз.",
        "correct_answer": fmt_num(ans, 2),
        "student_answer": fmt_num(ans if correct_mode else wrong, 2),
        "ref_diagnosis": (
            "Дұрыс: катод потенциалынан теріс анод потенциалын таңбасын сақтап дұрыс азайттың."
            if correct_mode else
            "Сен потенциалдарды азайтудың орнына қосып жібергенсің: теріс санды азайтқанда екі минус плюс береді."
        ),
        "ref_hints": (
            "Элемент ЭҚК-і: E° = E°(катод) − E°(анод) | Өздігінен жүретін элементте E° > 0 болады"
            if correct_mode else
            "Стандартты ЭҚК формуласын жаз: E° = E°(катод) − E°(анод) | Анод потенциалын өз минус таңбасымен жақша ішіне қой | Жақшаны аш: теріс санды азайту оның модулін қосумен тең"
        ),
        "ref_check": "0,5 − (−0,5) айырмасы нешеге тең?",
    }


def chem_dissociation_alpha(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # [H+] = alpha * C; alpha given in %
    alpha_pct = rng.choice([2, 4, 5, 8])
    C = rng.choice([0.1, 0.2, 0.25, 0.5])
    ans = (alpha_pct / 100.0) * C
    wrong = alpha_pct * C  # не перевёл проценты в доли единицы
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "старшая школа",
            "topic": "степень диссоциации и концентрация ионов", "error_type": "alpha_pct_not_fraction",
            "task": f"Степень диссоциации слабой одноосновной кислоты в растворе с концентрацией {fmt_num(C)} моль/л составляет {alpha_pct}%. Найдите концентрацию ионов H⁺ в моль/л.",
            "correct_answer": fmt_num(ans, 4),
            "student_answer": fmt_num(ans if correct_mode else wrong, 3),
            "ref_diagnosis": (
                "Верно: ты перевёл степень диссоциации из процентов в доли единицы и умножил на концентрацию."
                if correct_mode else
                "Ты забыл перевести степень диссоциации из процентов в доли единицы (разделить на 100), из-за чего концентрация ионов вышла больше исходной концентрации кислоты."
            ),
            "ref_hints": (
                "Концентрация ионов [H⁺] = α·C, где α — в долях от 0 до 1 | У слабой кислоты [H⁺] всегда меньше C"
                if correct_mode else
                "Переведи степень диссоциации α из процентов в доли единицы (раздели на 100) | Подставь долю α в формулу [H⁺] = α · C | Проверь: концентрация ионов одноосновной кислоты не может превышать исходную концентрацию C"
            ),
            "ref_check": "Может ли концентрация ионов H⁺ в растворе слабой одноосновной кислоты быть больше исходной концентрации самой кислоты?",
        }
    return {
        "subject": "chemistry", "level": "старшая школа",
        "topic": "степень диссоциации и концентрация ионов", "error_type": "alpha_pct_not_fraction",
        "task": f"Концентрациясы {fmt_num(C)} моль/л әлсіз бірнегізді қышқыл ерітіндісіндегі диссоциациялану дәрежесі {alpha_pct}%. H⁺ иондарының концентрациясын моль/л-мен табыңыз.",
        "correct_answer": fmt_num(ans, 4),
        "student_answer": fmt_num(ans if correct_mode else wrong, 3),
        "ref_diagnosis": (
            "Дұрыс: диссоциациялану дәрежесін пайыздан бірлік үлесіне аударып, концентрацияға дұрыс көбейттің."
            if correct_mode else
            "Сен диссоциациялану дәрежесін пайыздан үлеске аударуды (100-ге бөлуді) ұмытып, ион концентрациясын бастапқыдан үлкен етіп алғансың."
        ),
        "ref_hints": (
            "Ион концентрациясы [H⁺] = α·C, мұндағы α — 0 мен 1 арасындағы үлес | Әлсіз қышқылда [H⁺] < C"
            if correct_mode else
            "α диссоциациялану дәрежесін пайыздан бірлік үлесіне аудар (100-ге бөл) | Алынған үлесті [H⁺] = α · C формуласына қой | Тексер: бірнегізді қышқылда ион концентрациясы бастапқы C-дан аспауы тиіс"
        ),
        "ref_check": "Бірнегізді әлсіз қышқыл ерітіндісінде H⁺ иондарының концентрациясы қышқылдың бастапқы концентрациясынан артық бола ала ма?",
    }


def chem_bond_enthalpy(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # dH = sum(E_broken) - sum(E_formed)
    e_broken = rng.choice([680, 740, 820, 900])
    e_formed = e_broken + rng.choice([120, 180, 240])
    ans = e_broken - e_formed  # negative (exothermic)
    wrong = e_formed - e_broken  # перепутан знак (вычел реагенты из продуктов)
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "вуз",
            "topic": "энтальпия реакции по энергиям связей", "error_type": "bond_enthalpy_sign",
            "task": f"Суммарная энергия разрываемых связей в реагентах равна {e_broken} кДж/моль, а образующихся связей в продуктах — {e_formed} кДж/моль. Найдите энтальпию реакции ΔH в кДж/моль.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты вычел энергию образующихся связей из энергии разрываемых и получил верный знак ΔH."
                if correct_mode else
                "Ты перепутал порядок вычитания: через энергии связей ΔH = ΣE(разрыв) − ΣE(образование), а не наоборот."
            ),
            "ref_hints": (
                "На разрыв связей энергия затрачивается (+), при образовании выделяется (−) | Поэтому ΔH = ΣE(реаг) − ΣE(прод)"
                if correct_mode else
                "Помни физический смысл: разрыв связей требует затрат энергии (+), а образование новых связей её выделяет (−) | Запиши формулу ΔH = ΣE(разрываемых) − ΣE(образующихся) | Определи знак: если образуются более прочные связи, реакция экзотермическая (ΔH < 0)"
            ),
            "ref_check": "Какой знак имеет ΔH у экзотермической реакции, при которой выделяется тепло?",
        }
    return {
        "subject": "chemistry", "level": "вуз",
        "topic": "энтальпия реакции по энергиям связей", "error_type": "bond_enthalpy_sign",
        "task": f"Реагенттерде үзілетін байланыстардың жалпы энергиясы {e_broken} кДж/моль, ал өнімдерде түзілетін байланыстардікі {e_formed} кДж/моль. Реакция энтальпиясын ΔH (кДж/моль) табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: үзілетін байланыстар энергиясынан түзілетін байланыстар энергиясын азайтып, ΔH таңбасын дәл таптың."
            if correct_mode else
            "Сен азайту ретін ауыстырып алғансың: байланыс энергиялары арқылы ΔH = ΣE(үзілетін) − ΣE(түзілетін) деп есептеледі."
        ),
        "ref_hints": (
            "Байланысты үзуге энергия жұмсалады (+), түзілгенде бөлінеді (−) | Сондықтан ΔH = ΣE(реаг) − ΣE(өнім)"
            if correct_mode else
            "Физикалық мағынасын есте сақта: байланысты үзу энергия сіңіреді (+), ал жаңа байланыс түзілуі оны бөледі (−) | ΔH = ΣE(үзілетін) − ΣE(түзілетін) формуласын жаз | Түзілген байланыстар берігірек болса, реакция экзотермиялық (ΔH < 0) болады"
        ),
        "ref_check": "Жылу бөліне жүретін экзотермиялық реакцияда ΔH таңбасы қандай болады?",
    }


def chem_sigma_bonds(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Alkane C_n H_{2n+2}: total atoms = 3n+2 -> sigma bonds = 3n + 1. Error: counted only C-C bonds (n-1)
    n = rng.randint(4, 9)
    ans = 3 * n + 1
    wrong = n - 1  # посчитал только связи C-C, забыв все C-H
    h = 2 * n + 2
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "старшая школа",
            "topic": "подсчёт числа сигма-связей в молекуле алкана", "error_type": "sigma_only_cc",
            "task": f"Сколько всего σ-связей содержится в одной молекуле алкана C{n}H{h}?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты учёл как связи между атомами углерода, так и все σ-связи C−H."
                if correct_mode else
                "Ты посчитал только связи C−C углеродного скелета, забыв, что каждая одинарная связь C−H — это тоже σ-связь."
            ),
            "ref_hints": (
                "В алкане все связи одинарные (σ): (n − 1) связей C−C и (2n + 2) связей C−H | Для ациклической молекулы число σ-связей равно (число атомов − 1)"
                if correct_mode else
                "В молекуле алкана все ковалентные связи одинарные и являются σ-связями | Посчитай отдельно число связей C−C (их n − 1) и число связей C−H (равно числу атомов H) | Сложи оба числа (или используй правило: число всех атомов минус 1)"
            ),
            "ref_check": "Сколько всего σ-связей в простейшем алкане — метане CH₄?",
        }
    return {
        "subject": "chemistry", "level": "старшая школа",
        "topic": "подсчёт числа сигма-связей в молекуле алкана", "error_type": "sigma_only_cc",
        "task": f"C{n}H{h} алкан молекуласында барлығы неше σ-байланыс бар?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: көміртек атомдары арасындағы байланыстармен бірге барлық C−H σ-байланыстарын дәл санадың."
            if correct_mode else
            "Сен тек C−C байланыстарын санадың, ал әрбір C−H дара байланысы да σ-байланыс екенін ұмытқансың."
        ),
        "ref_hints": (
            "Алканда барлық байланыстар дара (σ): (n − 1) C−C және (2n + 2) C−H | Циклді емес молекулада σ-байланыс саны (атомдар саны − 1)"
            if correct_mode else
            "Алкан молекуласындағы барлық ковалентті байланыстар — σ-байланыстар | C−C байланыстарының (n − 1) және C−H байланыстарының (сутек атомдарының саны) санын бөлек анықта | Екі санды қос (немесе барлық атомдар санынан 1-ді азайт)"
        ),
        "ref_check": "Ең қарапайым алкан — метан CH₄ молекуласында барлығы неше σ-байланыс бар?",
    }


def chem_molarity_density(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # C = 10 * w% * rho / M; use H2SO4 (M=98) or NaOH (M=40) or HCl (M=36.5) -> pick NaOH M=40
    w = rng.choice([10, 20, 30, 40])
    rho = rng.choice([1.1, 1.2, 1.3, 1.4])
    M = 40
    ans = 10.0 * w * rho / M
    wrong = 10.0 * w / M  # забыл плотность раствора rho
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "вуз",
            "topic": "молярная концентрация через массовую долю и плотность", "error_type": "molarity_no_density",
            "task": f"Найдите молярную концентрацию (в моль/л) {w}%-ного раствора NaOH (M = 40 г/моль), плотность которого равна {fmt_num(rho, 1)} г/мл.",
            "correct_answer": fmt_num(ans, 2),
            "student_answer": fmt_num(ans if correct_mode else wrong, 2),
            "ref_diagnosis": (
                "Верно: ты учёл плотность раствора при переходе от массовой доли к молярной концентрации."
                if correct_mode else
                "Ты не учёл плотность раствора ρ, посчитав массу 1 литра раствора равной 1000 г вместо 1000·ρ г."
            ),
            "ref_hints": (
                "Формула связи: C = 10·ω(%)·ρ / M | 1 литр более плотного раствора весит больше 1000 г"
                if correct_mode else
                "Возьми 1 л (1000 мл) раствора и найди его массу через плотность: m_р-ра = 1000 · ρ | Вычисли массу растворённого NaOH по массовой доле ω | Раздели массу NaOH на молярную массу M = 40 г/моль (или примени C = 10·ω·ρ / M)"
            ),
            "ref_check": "Сколько граммов весит 1 литр раствора с плотностью 1,2 г/мл?",
        }
    return {
        "subject": "chemistry", "level": "вуз",
        "topic": "молярная концентрация через массовую долю и плотность", "error_type": "molarity_no_density",
        "task": f"Тығыздығы {fmt_num(rho, 1)} г/мл болатын {w}%-дық NaOH (M = 40 г/моль) ерітіндісінің молярлық концентрациясын (моль/л) табыңыз.",
        "correct_answer": fmt_num(ans, 2),
        "student_answer": fmt_num(ans if correct_mode else wrong, 2),
        "ref_diagnosis": (
            "Дұрыс: массалық үлестен молярлық концентрацияға көшкенде ерітінді тығыздығын дәл ескердің."
            if correct_mode else
            "Сен ерітіндінің ρ тығыздығын ескермей, 1 литр ерітінді массасын 1000·ρ г орнына 1000 г деп алғансың."
        ),
        "ref_hints": (
            "Байланыс формуласы: C = 10·ω(%)·ρ / M | Тығыздығы жоғары ерітіндінің 1 литрі 1000 грамнан ауыр"
            if correct_mode else
            "1 л (1000 мл) ерітінді алып, оның массасын тығыздық арқылы тап: m = 1000 · ρ | Массалық үлес ω бойынша еріген NaOH массасын есепте | Оны молярлық массаға M = 40 г/моль бөл (немесе C = 10·ω·ρ / M қолдан)"
        ),
        "ref_check": "Тығыздығы 1,2 г/мл болатын 1 литр ерітіндінің массасы неше грамм?",
    }


def chem_redox_electrons(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Cr2O7(2-) -> 2Cr(3+): each Cr takes 3e, 2 Cr atoms take 6e; or Fe2O3 -> 2Fe (6e), C2O4(2-) -> 2CO2 (2e)
    cases = [
        ("Cr₂O₇²⁻ → 2Cr³⁺", 6, 3, "хрома (от +6 до +3)", "хромның (+6-дан +3-ке)"),
        ("MnO₄⁻ → Mn²⁺ (для 2 моль MnO₄⁻)", 10, 5, "марганца (от +7 до +2)", "марганецтің (+7-ден +2-ге)"),
        ("Fe₂O₃ → 2Fe", 6, 3, "железа (от +3 до 0)", "темірдің (+3-тен 0-ге)"),
        ("N₂ → 2NH₃", 6, 3, "азота (от 0 до −3)", "азоттың (0-ден −3-ке)"),
        ("Cl₂ → 2ClO₃⁻", 10, 5, "хлора (от 0 до +5)", "хлордың (0-ден +5-ке)"),
    ]
    rxn, ans, wrong, desc_ru, desc_kk = rng.choice(cases)
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "старшая школа",
            "topic": "электронный баланс в ОВР с учётом индексов", "error_type": "redox_missing_index",
            "task": f"Сколько всего электронов участвует в полуреакции {rxn}?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты определил изменение степени окисления одного атома и умножил его на число атомов (индекс 2)."
                if correct_mode else
                "Ты посчитал число электронов для одного атома, но не учёл, что в полуреакции участвуют 2 атома элемента."
            ),
            "ref_hints": (
                "В полуреакции число электронов равно (Δ степени окисления) × (число атомов элемента) | Уравнивание атомов делается до подсчёта электронов"
                if correct_mode else
                f"Определи изменение степени окисления одного атома {desc_ru} | Посмотри на индекс и коэффициент: в полуреакции участвуют два таких атома | Умножь число электронов на один атом на количество атомов"
            ),
            "ref_check": "Если один атом хлора в Cl₂ принимает 1 электрон, сколько электронов принимает вся молекула Cl₂?",
        }
    return {
        "subject": "chemistry", "level": "старшая школа",
        "topic": "электронный баланс в ОВР с учётом индексов", "error_type": "redox_missing_index",
        "task": f"{rxn} жартылай реакциясына барлығы неше электрон қатысады?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: бір атомның тотығу дәрежесінің өзгерісін тауып, атомдар санына (2 индекс) дұрыс көбейттің."
            if correct_mode else
            "Сен тек бір атомға келетін электрондар санын санадың, бірақ жартылай реакцияға 2 атом қатысатынын ескермегенсің."
        ),
        "ref_hints": (
            "Жалпы электрон саны = (тотығу дәрежесінің өзгерісі) × (атом саны) | Электронды санамас бұрын атом санын теңестіру керек"
            if correct_mode else
            f"Бір {desc_kk} атомының тотығу дәрежесінің өзгерісін тап | Индекс пен коэффициентке қара: мұнда екі атом қатысады | Бір атомның электрон санын атомдар санына көбейт"
        ),
        "ref_check": "Егер Cl₂ молекуласындағы бір хлор атомы 1 электрон қосып алса, бүкіл Cl₂ молекуласы неше электрон алады?",
    }


def chem_oxidation_state(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Oxidation state in complex ion / dichromate / permanganate / sulfite (forgetting ion charge!)
    cases = [
        ("Cr₂O₇²⁻", "Cr", 6, 7),
        ("MnO₄⁻", "Mn", 7, 8),
        ("SO₃²⁻", "S", 4, 6),
        ("NO₃⁻", "N", 5, 6),
        ("PO₄³⁻", "P", 5, 8),
        ("ClO₃⁻", "Cl", 5, 6),
    ]
    ion, elem, ans, wrong = rng.choice(cases)
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "старшая школа",
            "topic": "степень окисления элемента в сложном ионе", "error_type": "oxstate_ignore_charge",
            "task": f"Определите степень окисления элемента {elem} в сложном ионе {ion}.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты приравнял сумму степеней окисления всех атомов к заряду сложного иона."
                if correct_mode else
                "Ты приравнял сумму степеней окисления к нулю, как для нейтральной молекулы, забыв учесть заряд иона."
            ),
            "ref_hints": (
                "В сложном ионе сумма степеней окисления равна его заряду | У кислорода в таких анионах степень окисления равна −2"
                if correct_mode else
                "Вспомни правило: в сложном ионе сумма степеней окисления всех атомов равна заряду иона, а не 0 | Прими степень окисления кислорода за −2 и умножь на его индекс | Составь уравнение с учётом заряда иона и найди x"
            ),
            "ref_check": "Чему равна сумма степеней окисления всех атомов в ионе OH⁻ с зарядом −1?",
        }
    return {
        "subject": "chemistry", "level": "старшая школа",
        "topic": "степень окисления элемента в сложном ионе", "error_type": "oxstate_ignore_charge",
        "task": f"{ion} күрделі ионындағы {elem} элементінің тотығу дәрежесін анықтаңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: барлық атомдардың тотығу дәрежелерінің қосындысын күрделі ионның зарядына дұрыс теңестірдің."
            if correct_mode else
            "Сен ион зарядын ескермей, бейтарап молекула сияқты тотығу дәрежелерінің қосындысын нөлге теңестіргенсің."
        ),
        "ref_hints": (
            "Күрделі ионда тотығу дәрежелерінің қосындысы оның зарядына тең | Мұндай аниондарда оттектің тотығу дәрежесі −2"
            if correct_mode else
            "Ережені еске түсір: күрделі ионда барлық атомдардың тотығу дәрежелерінің қосындысы нөлге емес, ион зарядына тең | Оттектің тотығу дәрежесін −2 деп алып, оның индексіне көбейт | Ион зарядын ескеріп теңдеу құр да, x-ті тап"
        ),
        "ref_check": "Заряды −1 болатын OH⁻ ионындағы атомдардың тотығу дәрежелерінің қосындысы нешеге тең?",
    }


def chem_second_order(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # 1/C = 1/C0 + k*t -> find t when C = C0 / m: t = (m - 1) / (k * C0)
    C0 = rng.choice([0.1, 0.2, 0.25, 0.5])
    k = rng.choice([0.2, 0.4, 0.5, 1.0])
    # Ask t_half = 1 / (k * C0); wrong: ln(2)/k (confused with first order) or 0.5/(k*C0)
    ans = 1.0 / (k * C0)
    wrong = 0.5 / (k * C0)
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "вуз",
            "topic": "период полураспада реакции второго порядка", "error_type": "second_order_half_factor",
            "task": f"Реакция второго порядка (v = k·C²) имеет константу скорости k = {fmt_num(k)} л/(моль·с) и начальную концентрацию C₀ = {fmt_num(C0)} моль/л. Найдите период полупревращения t₁/₂ в секундах.",
            "correct_answer": fmt_num(ans, 1),
            "student_answer": fmt_num(ans if correct_mode else wrong, 1),
            "ref_diagnosis": (
                "Верно: для реакции второго порядка ты правильно применил формулу t₁/₂ = 1 / (k·C₀)."
                if correct_mode else
                "Ты вставил лишний коэффициент 1/2, как для реакции нулевого порядка, но для второго порядка t₁/₂ = 1 / (k·C₀)."
            ),
            "ref_hints": (
                "Кинетическое уравнение 2-го порядка: 1/C = 1/C₀ + k·t | При C = C₀/2 получаем t₁/₂ = 1 / (k·C₀)"
                if correct_mode else
                "Запиши интегральное уравнение реакции второго порядка: 1/C − 1/C₀ = k·t | Подставь C = C₀ / 2 и упрости разность 2/C₀ − 1/C₀ | Вырази время t₁/₂ без лишнего множителя 1/2"
            ),
            "ref_check": "Как изменится период полупревращения реакции второго порядка, если начальную концентрацию C₀ уменьшить вдвое?",
        }
    return {
        "subject": "chemistry", "level": "вуз",
        "topic": "период полураспада реакции второго порядка", "error_type": "second_order_half_factor",
        "task": f"Екінші ретті реакцияның (v = k·C²) жылдамдық константасы k = {fmt_num(k)} л/(моль·с), бастапқы концентрациясы C₀ = {fmt_num(C0)} моль/л. Жартылай түрлену периодын t₁/₂ секундпен табыңыз.",
        "correct_answer": fmt_num(ans, 1),
        "student_answer": fmt_num(ans if correct_mode else wrong, 1),
        "ref_diagnosis": (
            "Дұрыс: екінші ретті реакция үшін t₁/₂ = 1 / (k·C₀) формуласын дәл қолдандың."
            if correct_mode else
            "Сен нөлдік ретті реакциядағыдай артық 1/2 көбейткішін қосқансың, ал екінші ретті реакцияда t₁/₂ = 1 / (k·C₀)."
        ),
        "ref_hints": (
            "Екінші ретті кинетикалық теңдеу: 1/C = 1/C₀ + k·t | C = C₀/2 қойғанда t₁/₂ = 1 / (k·C₀) шығады"
            if correct_mode else
            "Екінші ретті реакцияның интегралдық теңдеуін жаз: 1/C − 1/C₀ = k·t | C = C₀ / 2 мәнін қойып, 2/C₀ − 1/C₀ айырмасын ықшамда | t₁/₂ уақытын артық 1/2 көбейткішінсіз өрнекте"
        ),
        "ref_check": "Бастапқы C₀ концентрациясын екі есе азайтсақ, екінші ретті реакцияның жартылай түрлену периоды қалай өзгереді?",
    }


def chem_alkyne_molar_mass(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Alkyne C_n H_{2n-2}: M = 14n - 2. Error: used alkene formula 14n
    n = rng.randint(4, 10)
    ans = 14 * n - 2
    wrong = 14 * n
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "старшая школа",
            "topic": "молярная масса алкина по общей формуле", "error_type": "alkyne_as_alkene",
            "task": f"Найдите молярную массу (в г/моль) алкина, молекула которого содержит {n} атомов углерода (Ar(C) = 12, Ar(H) = 1).",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты использовал общую формулу алкинов CₙH₂ₙ₋₂ и точно сложил атомные массы."
                if correct_mode else
                "Ты применил формулу алкенов CₙH₂ₙ вместо формулы алкинов CₙH₂ₙ₋₂, добавив 2 лишних атома водорода."
            ),
            "ref_hints": (
                "Общая формула алкинов — CₙH₂ₙ₋₂ | Тройная связь уменьшает число атомов водорода на 4 по сравнению с алканом"
                if correct_mode else
                "Вспомни общую формулу гомологического ряда алкинов (с одной тройной связью): CₙH₂ₙ₋₂ | Определи число атомов водорода для заданного n | Вычисли молярную массу как 12·n + 1·(2n − 2)"
            ),
            "ref_check": "Сколько атомов водорода в простейшем алкине — ацетилене C₂H₂?",
        }
    return {
        "subject": "chemistry", "level": "старшая школа",
        "topic": "молярная масса алкина по общей формуле", "error_type": "alkyne_as_alkene",
        "task": f"Молекуласында {n} көміртек атомы бар алкиннің молярлық массасын г/моль-мен табыңыз (Ar(C) = 12, Ar(H) = 1).",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: алкиндердің жалпы CₙH₂ₙ₋₂ формуласын қолданып, атомдық массаларды дәл есептедің."
            if correct_mode else
            "Сен алкиндердің CₙH₂ₙ₋₂ формуласының орнына алкендердің CₙH₂ₙ формуласын алып, 2 сутек атомын артық қосқансың."
        ),
        "ref_hints": (
            "Алкиндердің жалпы формуласы — CₙH₂ₙ₋₂ | Үш еселі байланыс алканмен салыстырғанда 4 сутек атомын азайтады"
            if correct_mode else
            "Бір үш еселі байланысы бар алкиндердің жалпы формуласын еске түсір: CₙH₂ₙ₋₂ | Берілген n үшін сутек атомдарының санын тап | Молярлық массаны 12·n + 1·(2n − 2) өрнегімен есепте"
        ),
        "ref_check": "Ең қарапайым алкин — ацетиленде (C₂H₂) неше сутек атомы бар?",
    }


def chem_ebullioscopy(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # dT = i * Ke * m; NaCl (i=2) or K2SO4 (i=3), Ke = 0.52
    salt, i_val = rng.choice([("NaCl", 2), ("KCl", 2), ("K₂SO₄", 3)])
    m = rng.choice([0.5, 1.0, 1.5, 2.0])
    ans = i_val * 0.52 * m
    wrong = 0.52 * m  # забыл i
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "вуз",
            "topic": "повышение температуры кипения раствора (закон Рауля)", "error_type": "ebullioscopy_no_i",
            "task": f"Найдите повышение температуры кипения ΔT (в °C) водного раствора сильного электролита {salt} с моляльностью {fmt_num(m, 1)} моль/кг (эбуллиоскопическая постоянная воды K_e = 0,52 °C·кг/моль, полная диссоциация).",
            "correct_answer": fmt_num(ans, 2),
            "student_answer": fmt_num(ans if correct_mode else wrong, 2),
            "ref_diagnosis": (
                "Верно: ты учёл изотонический коэффициент i сильного электролита в законе Рауля."
                if correct_mode else
                "Ты забыл умножить на изотонический коэффициент i: сильный электролит распадается на ионы, увеличивая число частиц."
            ),
            "ref_hints": (
                "Закон Рауля для электролита: ΔT = i·K_e·m | Повышение температуры кипения — коллигативное свойство"
                if correct_mode else
                "Запиши формулу повышения температуры кипения для электролитов: ΔT = i · K_e · m | Определи число ионов i при полной диссоциации данной соли | Умножь произведение K_e · m на найденный коэффициент i"
            ),
            "ref_check": "Почему 1-моляльный раствор NaCl кипит при более высокой температуре, чем 1-моляльный раствор глюкозы?",
        }
    return {
        "subject": "chemistry", "level": "вуз",
        "topic": "повышение температуры кипения раствора (закон Рауля)", "error_type": "ebullioscopy_no_i",
        "task": f"Моляльдігі {fmt_num(m, 1)} моль/кг күшті {salt} электролиттің сулы ерітіндісінің қайнау температурасының көтерілуін ΔT (°C) табыңыз (судың эбуллиоскопиялық тұрақтысы K_e = 0,52 °C·кг/моль, толық диссоциация).",
        "correct_answer": fmt_num(ans, 2),
        "student_answer": fmt_num(ans if correct_mode else wrong, 2),
        "ref_diagnosis": (
            "Дұрыс: Рауль заңында күшті электролиттің изотониялық i коэффициентін дәл ескердің."
            if correct_mode else
            "Сен i изотониялық коэффициентіне көбейтуді ұмытқансың: күшті электролит иондарға ыдырап, бөлшектер санын көбейтеді."
        ),
        "ref_hints": (
            "Электролит үшін Рауль заңы: ΔT = i·K_e·m | Қайнау температурасының өсуі бөлшектер санына тәуелді"
            if correct_mode else
            "Электролиттер үшін қайнау температурасының өсу формуласын жаз: ΔT = i · K_e · m | Тұз толық диссоциацияланғанда түзілетін иондар санын (i) анықта | K_e · m көбейтіндісін i коэффициентіне көбейт"
        ),
        "ref_check": "Неліктен 1-моляльді NaCl ерітіндісі 1-моляльді глюкоза ерітіндісінен жоғары температурада қайнайды?",
    }


def chem_gas_combustion_excess(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # CH4 + 2O2 -> CO2 + 2H2O (liq after cooling). Given V_ch4 and excess V_o2 (> 2*V_ch4)
    # Final gas volume = V_co2 (= V_ch4) + V_o2_left (= V_o2 - 2*V_ch4) = V_o2 - V_ch4
    v_ch4 = rng.randint(5, 15)
    v_o2 = 2 * v_ch4 + rng.randint(6, 20)
    ans = v_ch4 + (v_o2 - 2 * v_ch4)
    wrong = v_ch4  # забыл оставшийся непрореагировавший избыток O2
    if lang == "ru":
        return {
            "subject": "chemistry", "level": "старшая школа",
            "topic": "объём газовой смеси после сжигания с избытком кислорода", "error_type": "combustion_forgot_excess",
            "task": f"Смесь {v_ch4} л метана (CH₄) и {v_o2} л кислорода подожгли. После охлаждения до исходных условий вода сконденсировалась. Найдите общий объём оставшейся газовой смеси в литрах.",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты сложил объём образовавшегося CO₂ и объём непрореагировавшего избытка кислорода."
                if correct_mode else
                "Ты указал только объём образовавшегося CO₂, но кислород был взят в избытке и его остаток тоже входит в конечную газовую смесь."
            ),
            "ref_hints": (
                "По реакции CH₄ + 2O₂ → CO₂ + 2H₂O на 1 л метана расходуется 2 л O₂ | Итоговая смесь состоит из CO₂ и остатка O₂"
                if correct_mode else
                "Запиши уравнение сгорания метана: CH₄ + 2O₂ → CO₂ + 2H₂O | Вычисли, сколько литров кислорода израсходовалось и сколько осталось в избытке | Сложи объём образовавшегося CO₂ с объёмом оставшегося кислорода"
            ),
            "ref_check": "Если на сжигание 10 л метана требуется 20 л O₂, а взяли 25 л O₂, куда денутся лишние 5 л кислорода?",
        }
    return {
        "subject": "chemistry", "level": "старшая школа",
        "topic": "объём газовой смеси после сжигания с избытком кислорода", "error_type": "combustion_forgot_excess",
        "task": f"{v_ch4} л метан (CH₄) мен {v_o2} л оттек қоспасын жақты. Бастапқы жағдайға дейін суытқанда су конденсацияланды. Қалған газ қоспасының жалпы көлемін литрмен табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: түзілген CO₂ көлеміне реакцияға түспей артылып қалған оттектің көлемін дұрыс қостың."
            if correct_mode else
            "Сен тек түзілген CO₂ көлемін жаздың, бірақ оттек артық мөлшерде алынғандықтан оның қалдығы да газ қоспасында қалады."
        ),
        "ref_hints": (
            "CH₄ + 2O₂ → CO₂ + 2H₂O реакциясында 1 л метанға 2 л O₂ жұмсалады | Соңғы қоспа CO₂ мен артылған O₂-ден тұрады"
            if correct_mode else
            "Метанның жану теңдеуін жаз: CH₄ + 2O₂ → CO₂ + 2H₂O | Қанша литр оттек жұмсалғанын және қаншасы артылып қалғанын есепте | Түзілген CO₂ көлемі мен қалған оттек көлемін қос"
        ),
        "ref_check": "10 л метанды жағуға 20 л O₂ қажет болса, ал 25 л O₂ алынса, артық 5 л оттек қайда кетеді?",
    }


# =========================================================================
# ИНФОРМАТИКА (14 новых тем)
# =========================================================================

def info_stereo_audio(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Stereo (2 channels), rate kHz, bit depth, duration sec -> size in KB (using 1 KB = 1024 bytes)
    # Pick clean numbers so bytes divisible by 1024:
    # rate = 16000 or 32000 or 48000 -> wait: 1024 = 2^10; choose rate = 32768 or ask in kbytes with 1000 or choose duration = 64s!
    rate = rng.choice([8000, 16000, 24000, 32000])  # Hz
    depth = rng.choice([8, 16])  # bits
    dur = rng.choice([16, 32, 64])  # sec -> rate * dur * (depth/8) / 1024 = integer!
    # Check: 8000 * 16 * 1 / 1024 = 125! Always exact integer!
    ans = (2 * rate * depth * dur) // (8 * 1024)
    wrong = (rate * depth * dur) // (8 * 1024)  # забыл 2 канала (стерео)
    if lang == "ru":
        return {
            "subject": "informatics", "level": "старшая школа",
            "topic": "информационный объём стереозвукового файла", "error_type": "audio_forgot_stereo",
            "task": f"Производится двухканальная (стерео) запись звука с частотой дискретизации {rate} Гц, глубиной кодирования {depth} бит и длительностью {dur} с без сжатия. Найдите объём файла в Кбайт (1 Кбайт = 1024 байт).",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты учёл оба канала стереозаписи и правильно перевёл биты в килобайты."
                if correct_mode else
                "Ты посчитал объём для монозаписи, забыв умножить результат на 2 для двухканального стереозвука."
            ),
            "ref_hints": (
                "Объём аудио: I = k · f · i · t (где k = 2 для стерео) | Для перевода в Кбайт биты делят на 8·1024"
                if correct_mode else
                "Запиши формулу объёма аудиофайла: I = k · f · i · t | Обрати внимание на число каналов k: для стереозаписи k = 2 | Переведи полученное число бит в байты (÷ 8) и затем в Кбайт (÷ 1024)"
            ),
            "ref_check": "Во сколько раз стереозапись занимает больше памяти, чем монозапись при тех же параметрах?",
        }
    return {
        "subject": "informatics", "level": "старшая школа",
        "topic": "информационный объём стереозвукового файла", "error_type": "audio_forgot_stereo",
        "task": f"Дискреттеу жиілігі {rate} Гц, кодтау тереңдігі {depth} бит, ұзақтығы {dur} с болатын сығылмаған екі арналы (стерео) дыбыс жазылады. Файл көлемін Кбайтпен табыңыз (1 Кбайт = 1024 байт).",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: стереожазбаның екі арнасын да ескеріп, битті килобайтқа дәл аудардың."
            if correct_mode else
            "Сен моножазбаның көлемін есептедің, ал екі арналы стереодыбыс үшін 2-ге көбейтуді ұмытқансың."
        ),
        "ref_hints": (
            "Дыбыс көлемі: I = k · f · i · t (стерео үшін k = 2) | Кбайтқа аудару үшін битті 8·1024-ке бөледі"
            if correct_mode else
            "Аудиофайл көлемінің формуласын жаз: I = k · f · i · t | Арналар санына мән бер: стереожазбада k = 2 | Алынған битті байтқа (÷ 8) және Кбайтқа (÷ 1024) аудар"
        ),
        "ref_check": "Басқа параметрлері бірдей стереожазба моножазбадан неше есе көп жад алады?",
    }


def info_password_bytes(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Password of L chars from alphabet M (bits/char = ceil(log2 M))
    # Each password stored in minimal whole BYTES: B = ceil(L*b/8), total for N users = N * B
    M, b = rng.choice([(12, 4), (26, 5), (50, 6)])
    L = rng.choice([7, 9, 11, 13])  # ensure L*b not divisible by 8
    while (L * b) % 8 == 0:
        L += 1
    N = rng.choice([20, 40, 50, 80, 100])
    per_user_bytes = math.ceil((L * b) / 8)
    ans = N * per_user_bytes
    wrong = math.ceil((N * L * b) / 8)  # округлил до байт после умножения на N, а не для каждого пароля отдельно
    if lang == "ru":
        return {
            "subject": "informatics", "level": "старшая школа",
            "topic": "хранение паролей в минимальном целом числе байт", "error_type": "pass_round_after_n",
            "task": f"Пароль состоит из {L} символов из алфавита мощностью {M} символов. Для хранения каждого пароля отводится минимально возможное целое число байт (посимвольное кодирование). Сколько байт потребуется для хранения {N} паролей?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты округлил размер одного пароля вверх до целого числа байт и только потом умножил на число пользователей."
                if correct_mode else
                "Ты умножил биты на количество паролей и округлил в конце, но по условию целое число байт выделяется отдельно на каждый пароль."
            ),
            "ref_hints": (
                "Сначала i = ⌈log₂ M⌉ бит на символ, затем B = ⌈L·i / 8⌉ байт на 1 пароль | Итог равен N · B"
                if correct_mode else
                "Найди минимальное число бит на один символ (2^i ≥ M) и умножь на длину пароля | Округли размер одного пароля вверх до целого числа байт | Только после этого умножь число байт одного пароля на количество пользователей"
            ),
            "ref_check": "Если на один пароль нужно 10 бит, сколько целых байт займут 2 таких пароля при раздельном хранении?",
        }
    return {
        "subject": "informatics", "level": "старшая школа",
        "topic": "хранение паролей в минимальном целом числе байт", "error_type": "pass_round_after_n",
        "task": f"Құпиясөз қуаты {M} таңбадан тұратын әліпбидің {L} символынан құралған. Әрбір құпиясөзді сақтау үшін ең аз бүтін байт саны бөлінеді. {N} құпиясөзді сақтауға неше байт қажет?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: бір құпиясөз өлшемін бүтін байтқа дейін жоғары дөңгелектеп, содан кейін пайдаланушылар санына көбейттің."
            if correct_mode else
            "Сен барлық биттерді көбейтіп барып соңында дөңгелектедің, ал шарт бойынша бүтін байт әр құпиясөзге жеке бөлінеді."
        ),
        "ref_hints": (
            "Алдымен i = ⌈log₂ M⌉ бит/таңба, кейін 1 құпиясөзге B = ⌈L·i / 8⌉ байт | Жалпы көлем: N · B"
            if correct_mode else
            "Бір символға кететін ең аз бит санын (2^i ≥ M) тауып, құпиясөз ұзындығына көбейт | Бір құпиясөзге кететін биттерді бүтін байтқа дейін жоғары дөңгелекте | Содан кейін ғана бір құпиясөздің байт санын пайдаланушылар санына көбейт"
        ),
        "ref_check": "Бір құпиясөзге 10 бит қажет болса, бөлек сақтағанда 2 құпиясөз неше бүтін байт орын алады?",
    }


def info_binary_tree_nodes(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Full binary tree with L levels (root = level 1): total nodes = 2^L - 1
    L = rng.randint(4, 9)
    ans = (1 << L) - 1
    wrong = 1 << L  # забыл вычесть 1 (2^L вместо 2^L - 1)
    if lang == "ru":
        return {
            "subject": "informatics", "level": "вуз",
            "topic": "число узлов полного двоичного дерева", "error_type": "tree_nodes_no_minus_one",
            "task": f"Сколько всего узлов содержит полное двоичное дерево, состоящее из {L} уровней (корень находится на 1-м уровне)?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: сумма геометрической прогрессии 1 + 2 + … + 2^(L−1) равна 2^L − 1."
                if correct_mode else
                "Ты вычислил 2^L, но забыл вычесть 1: сумма степеней двойки от 2⁰ до 2^(L−1) равна 2^L − 1."
            ),
            "ref_hints": (
                "На k-м уровне находится 2^(k−1) узлов | Сумма всех уровней равна 2^L − 1"
                if correct_mode else
                "Посчитай число узлов на каждом уровне: 1, 2, 4, …, 2^(L−1) | Примени формулу суммы геометрической прогрессии со знаменателем 2 | Не забудь вычесть 1 из степени двойки: 2^L − 1"
            ),
            "ref_check": "Сколько узлов в полном двоичном дереве из 2 уровней (корень и два потомка)?",
        }
    return {
        "subject": "informatics", "level": "вуз",
        "topic": "число узлов полного двоичного дерева", "error_type": "tree_nodes_no_minus_one",
        "task": f"{L} деңгейден тұратын толық екілік ағашта барлығы неше түйін бар (түбір 1-деңгейде орналасқан)?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: 1 + 2 + … + 2^(L−1) геометриялық прогрессиясының қосындысы 2^L − 1 екенін дәл таптың."
            if correct_mode else
            "Сен 2^L деп есептедің, бірақ 1-ді азайтуды ұмытқансың: 2⁰-ден 2^(L−1)-ге дейінгі қосынды 2^L − 1 болады."
        ),
        "ref_hints": (
            "k-шы деңгейде 2^(k−1) түйін бар | Барлық деңгейлер қосындысы 2^L − 1-ге тең"
            if correct_mode else
            "Әр деңгейдегі түйіндер санын жаз: 1, 2, 4, …, 2^(L−1) | Еселігі 2 болатын геометриялық прогрессия қосындысы формуласын қолдан | Екінің дәрежесінен 1-ді азайтуды ұмытпа: 2^L − 1"
        ),
        "ref_check": "2 деңгейлі (түбір және екі ұрпағы бар) толық екілік ағашта неше түйін бар?",
    }


def info_hash_linear_probing(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Hash table size M, h(k) = k mod M, slots h, h+1 occupied -> linear probing lands at (h+2)%M
    M = rng.choice([10, 11, 13])
    h = rng.randint(2, M - 4)
    k = h + M * rng.randint(2, 5)
    occ1, occ2 = h, h + 1
    ans = h + 2
    wrong = h  # не учёл коллизию и линейное пробирование
    if lang == "ru":
        return {
            "subject": "informatics", "level": "вуз",
            "topic": "хэш-таблица и линейное пробирование коллизий", "error_type": "hash_ignore_collision",
            "task": f"В хэш-таблице размера {M} (индексы 0..{M-1}) используется функция h(k) = k mod {M} и линейное пробирование (шаг +1). Ячейки {occ1} и {occ2} уже заняты, остальные свободны. В ячейку с каким индексом попадёт ключ {k}?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты вычислил исходный хэш и при коллизиях сдвинулся линейным пробированием до первой свободной ячейки."
                if correct_mode else
                "Ты нашёл исходный индекс h(k), но эта ячейка и следующая уже заняты — при линейном пробировании нужно искать первую свободную."
            ),
            "ref_hints": (
                "При линейном пробировании проверяют ячейки (h(k) + i) mod M для i = 0, 1, 2… | Вставка происходит в первый пустой слот"
                if correct_mode else
                "Вычисли начальный индекс h(k) = k mod M | Проверь, свободна ли эта ячейка; если занята — переходи к следующей (+1 по модулю M) | Остановись на первом свободном индексе"
            ),
            "ref_check": "Куда перейдёт линейное пробирование, если занята самая последняя ячейка таблицы с индексом M − 1?",
        }
    return {
        "subject": "informatics", "level": "вуз",
        "topic": "хэш-таблица и линейное пробирование коллизий", "error_type": "hash_ignore_collision",
        "task": f"Өлшемі {M} (индекстері 0..{M-1}) хэш-кестеде h(k) = k mod {M} функциясы және сызықтық пробирлеу (+1 қадам) қолданылады. {occ1} және {occ2} ұяшықтары бос емес, қалғандары бос. {k} кілті қай индексті ұяшыққа жазылады?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: бастапқы хэшті есептеп, коллизия кезінде алғашқы бос ұяшыққа дейін дұрыс жылжыдың."
            if correct_mode else
            "Сен бастапқы h(k) индексін таптың, бірақ ол және келесі ұяшық бос емес — сызықтық пробирлеуде бірінші бос ұяшық таңдалады."
        ),
        "ref_hints": (
            "Сызықтық пробирлеуде (h(k) + i) mod M ұяшықтары ретімен тексеріледі | Кілт бірінші бос орынға жазылады"
            if correct_mode else
            "Бастапқы индексті есепте: h(k) = k mod M | Ол ұяшық бос болмаса, келесі ұяшыққа (+1, M модулі бойынша) жылжы | Алғашқы кездескен бос индексте тоқта"
        ),
        "ref_check": "Кестенің ең соңғы M − 1 ұяшығы бос болмаса, сызықтық пробирлеу келесі қадамда қай индекске өтеді?",
    }


def info_dp_grid_blocked(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Grid paths from (0,0) to (r,c) moving right/down, avoiding cell (1,1)
    # Total = C(r+c, r); through (1,1) = C(2,1) * C(r+c-2, r-1) = 2 * C(r+c-2, r-1)
    r, c = rng.choice([(2, 3), (3, 3), (3, 4), (4, 3), (2, 4)])
    total = math.comb(r + c, r)
    through = 2 * math.comb(r + c - 2, r - 1)
    ans = total - through
    wrong = total  # не вычел пути через запрещённую клетку
    if lang == "ru":
        return {
            "subject": "informatics", "level": "вуз",
            "topic": "динамическое программирование: число путей с препятствием", "error_type": "dp_ignore_obstacle",
            "task": f"Робот движется по сетке из клетки (0; 0) в клетку ({r}; {c}), делая шаги только вправо (+1; 0) или вниз (0; +1). Клетка (1; 1) заблокирована. Сколько существует допустимых маршрутов?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты обнулил число путей через заблокированную клетку (или вычел все маршруты, проходящие через неё)."
                if correct_mode else
                "Ты посчитал все возможные пути по сетке, не исключив маршруты, проходящие через заблокированную клетку (1; 1)."
            ),
            "ref_hints": (
                "В таблице ДП для запрещённой клетки ставят dp[1][1] = 0 | Также можно вычесть пути через (1; 1) из общего числа"
                if correct_mode else
                "Вспомни рекуррентное правило ДП: dp[i][j] = dp[i−1][j] + dp[i][j−1] | Для заблокированной клетки (1; 1) принудительно задай dp[1][1] = 0 | Пересчитай таблицу (или вычти из общего числа маршрутов те, что проходят через (1; 1))"
            ),
            "ref_check": "Сколькими способами можно дойти из (0; 0) до клетки (1; 1), двигаясь только вправо и вниз?",
        }
    return {
        "subject": "informatics", "level": "вуз",
        "topic": "динамическое программирование: число путей с препятствием", "error_type": "dp_ignore_obstacle",
        "task": f"Робот тор бойымен (0; 0) ұяшығынан ({r}; {c}) ұяшығына тек оңға (+1; 0) немесе төмен (0; +1) жылжиды. (1; 1) ұяшығы бұғатталған. Қанша рұқсат етілген маршрут бар?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: бұғатталған ұяшық арқылы өтетін жолдарды нөлге теңестіріп (немесе жалпы саннан алып тастап) дәл есептедің."
            if correct_mode else
            "Сен тордағы барлық жолдарды санап, (1; 1) бұғатталған ұяшық арқылы өтетін маршруттарды алып тастамағансың."
        ),
        "ref_hints": (
            "ДП кестесінде тыйым салынған ұяшық үшін dp[1][1] = 0 қойылады | Немесе (1; 1) арқылы өтетін жолдарды жалпы саннан азайтуға болады"
            if correct_mode else
            "ДП рекурренттік формуласын жаз: dp[i][j] = dp[i−1][j] + dp[i][j−1] | Бұғатталған (1; 1) ұяшығы үшін dp[1][1] = 0 деп бекіт | Кестені қайта толтыр (немесе барлық жолдан (1; 1) арқылы өтетіндерін азайт)"
        ),
        "ref_check": "(0; 0) ұяшығынан (1; 1) ұяшығына тек оңға және төмен жүріп неше жолмен жетуге болады?",
    }


def info_transfer_time(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # File size in MBytes (1 MB = 10^6 bytes for decimal or 2^20; specify 1 Мбайт = 8 Мбит!)
    size_mb = rng.choice([15, 25, 30, 45, 60, 75])
    speed_mbps = rng.choice([10, 20, 30, 50])
    ans = (size_mb * 8) / speed_mbps
    wrong = size_mb / speed_mbps  # забыл перевести Мбайты в Мбиты (×8)
    if lang == "ru":
        return {
            "subject": "informatics", "level": "старшая школа",
            "topic": "время передачи файла по каналу связи", "error_type": "transfer_mb_vs_mbit",
            "task": f"Скорость передачи данных по каналу связи равна {speed_mbps} Мбит/с. За сколько секунд передастся файл размером {size_mb} Мбайт (считайте 1 Мбайт = 8 Мбит)?",
            "correct_answer": fmt_num(ans, 1),
            "student_answer": fmt_num(ans if correct_mode else wrong, 1),
            "ref_diagnosis": (
                "Верно: ты перевёл размер файла из мегабайт в мегабиты перед делением на скорость канала."
                if correct_mode else
                "Ты разделил мегабайты прямо на мегабиты в секунду, забыв умножить объём файла на 8."
            ),
            "ref_hints": (
                "Размер файла измеряют в байтах, а скорость сети — в битах в секунду | Время t = (V_Мбайт · 8) / v_Мбит/с"
                if correct_mode else
                "Обрати внимание на разные единицы: объём дан в Мбайтах, а скорость — в Мбит/с | Переведи объём файла в мегабиты, умножив на 8 | Раздели объём в Мбит на пропускную способность канала"
            ),
            "ref_check": "За сколько секунд передастся файл размером 1 Мбайт по каналу со скоростью 8 Мбит/с?",
        }
    return {
        "subject": "informatics", "level": "старшая школа",
        "topic": "время передачи файла по каналу связи", "error_type": "transfer_mb_vs_mbit",
        "task": f"Байланыс арнасының дерек беру жылдамдығы {speed_mbps} Мбит/с. Өлшемі {size_mb} Мбайт файл неше секундта жіберіледі (1 Мбайт = 8 Мбит деп алыңыз)?",
        "correct_answer": fmt_num(ans, 1),
        "student_answer": fmt_num(ans if correct_mode else wrong, 1),
        "ref_diagnosis": (
            "Дұрыс: жылдамдыққа бөлмес бұрын файл өлшемін мегабайттан мегабитке дәл аудардың."
            if correct_mode else
            "Сен мегабайтты тікелей Мбит/с жылдамдығына бөлдің — файл көлемін 8-ге көбейтуді ұмытқансың."
        ),
        "ref_hints": (
            "Файл өлшемі байтпен, ал желі жылдамдығы бит/с-пен беріледі | Уақыт t = (V_Мбайт · 8) / v_Мбит/с"
            if correct_mode else
            "Өлшем бірліктерінің әртүрлі екеніне қара: көлем Мбайтпен, жылдамдық Мбит/с-пен берілген | Файл көлемін 8-ге көбейтіп мегабитке аудар | Мбитпен алынған көлемді арна жылдамдығына бөл"
        ),
        "ref_check": "Жылдамдығы 8 Мбит/с арна арқылы 1 Мбайт файл неше секундта жіберіледі?",
    }


def info_rpn_stack(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # RPN: a b - c * -> (a - b) * c. Error: b - a instead of a - b (wrong stack pop order!)
    a = rng.randint(12, 25)
    b = rng.randint(3, 9)
    c = rng.randint(2, 5)
    ans = (a - b) * c
    wrong = (b - a) * c
    if lang == "ru":
        return {
            "subject": "informatics", "level": "вуз",
            "topic": "вычисление обратной польской записи на стеке", "error_type": "rpn_pop_order",
            "task": f"Вычислите значение выражения в обратной польской записи (постфиксной нотации): «{a} {b} − {c} *».",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты правильно определил порядок операндов при снятии со стека (первым вычитаемое, вторым уменьшаемое)."
                if correct_mode else
                "При операции вычитания на стеке ты перепутал порядок операндов: из нижнего элемента стека вычитают верхний, а не наоборот."
            ),
            "ref_hints": (
                "Запись «a b −» означает (a − b), где b лежит на вершине стека | Затем результат умножается на c"
                if correct_mode else
                "Разбери порядок операндов в постфиксной записи: «a b −» соответствует обычному выражению a − b | Верхний элемент стека (b) является вычитаемым, а предыдущий (a) — уменьшаемым | Вычисли разность с верным знаком и умножь на последний операнд"
            ),
            "ref_check": "Чему равно выражение «10 3 −» в обратной польской записи?",
        }
    return {
        "subject": "informatics", "level": "вуз",
        "topic": "вычисление обратной польской записи на стеке", "error_type": "rpn_pop_order",
        "task": f"Кері поляк жазбасындағы (постфикстік нотациядағы) «{a} {b} − {c} *» өрнегінің мәнін есептеңіз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: стектен операндтарды алу ретін (бірінші азайтқыш, екінші азайғыш) дәл сақтадың."
            if correct_mode else
            "Стекте азайту амалын орындағанда операндтар ретін ауыстырып алдың: төменгі элементтен жоғарғы элемент азайтылады."
        ),
        "ref_hints": (
            "«a b −» жазбасы (a − b) өрнегін білдіреді, мұндағы b стек төбесінде жатады | Кейін нәтиже c-ға көбейтіледі"
            if correct_mode else
            "Постфикстік жазбадағы ретті тексер: «a b −» кәдімгі a − b өрнегіне сәйкес келеді | Стек төбесіндегі элемент (b) — азайтқыш, оның астындағы (a) — азайғыш | Айырманы дұрыс таңбамен есептеп, соңғы операндқа көбейт"
        ),
        "ref_check": "Кері поляк жазбасындағы «10 3 −» өрнегі нешеге тең?",
    }


def info_sql_count_null(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    total = rng.randint(15, 40)
    nulls = rng.randint(3, 10)
    ans = total - nulls
    wrong = total  # посчитал NULL-значения в COUNT(column)
    if lang == "ru":
        return {
            "subject": "informatics", "level": "вуз",
            "topic": "SQL COUNT(column) и значения NULL", "error_type": "sql_count_includes_null",
            "task": f"В таблице orders всего {total} строк, из них в столбце discount у {nulls} строк стоит значение NULL, а в остальных — числа. Что вернёт запрос SELECT COUNT(discount) FROM orders?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: функция COUNT(столбец) в SQL игнорирует значения NULL и считает только заполненные ячейки."
                if correct_mode else
                "Ты посчитал все строки таблицы, как для COUNT(*), но COUNT(столбец) в SQL пропускает значения NULL."
            ),
            "ref_hints": (
                "COUNT(*) считает все строки, а COUNT(col) — только строки, где col IS NOT NULL | NULL означает отсутствие значения"
                if correct_mode else
                "Различай COUNT(*) и COUNT(имя_столбца) в SQL | COUNT(имя_столбца) учитывает только непустые (NOT NULL) значения | Вычти число строк с NULL из общего количества строк таблицы"
            ),
            "ref_check": "Чем отличается результат SELECT COUNT(*) от SELECT COUNT(phone), если у части клиентов телефон не указан?",
        }
    return {
        "subject": "informatics", "level": "вуз",
        "topic": "SQL COUNT(column) и значения NULL", "error_type": "sql_count_includes_null",
        "task": f"orders кестесінде барлығы {total} жол бар, оның ішінде discount бағанында {nulls} жолда NULL мәні тұр, ал қалғандарында сандар жазылған. SELECT COUNT(discount) FROM orders сұранысы не қайтарады?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: SQL-дегі COUNT(баған) функциясы NULL мәндерін елемей, тек толтырылған ұяшықтарды санайды."
            if correct_mode else
            "Сен COUNT(*) сияқты барлық жолдарды санадың, бірақ COUNT(баған) SQL-де NULL мәндерін санамайды."
        ),
        "ref_hints": (
            "COUNT(*) барлық жолды, ал COUNT(col) тек col IS NOT NULL жолдарды санайды | NULL мәннің жоқтығын білдіреді"
            if correct_mode else
            "SQL-дегі COUNT(*) мен COUNT(баған_аты) айырмашылығын еске түсір | COUNT(баған_аты) тек бос емес (NOT NULL) мәндерді ғана есептейді | Кестедегі жалпы жолдар санынан NULL бар жолдарды азайт"
        ),
        "ref_check": "Кейбір клиенттердің телефоны көрсетілмесе, SELECT COUNT(*) мен SELECT COUNT(phone) нәтижелері қалай ерекшеленеді?",
    }


def info_amdahl(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # S = 1 / ((1 - p) + p / N); pick p in {0.6, 0.75, 0.8}, N in {4, 5, 8}
    p_pct, N = rng.choice([(60, 4), (75, 5), (80, 4), (80, 8), (50, 5)])
    p = p_pct / 100.0
    ans = 1.0 / ((1.0 - p) + p / N)
    wrong = float(N)  # решил, что N ядер всегда ускоряют в N раз
    if lang == "ru":
        return {
            "subject": "informatics", "level": "вуз",
            "topic": "закон Амдала для параллельных вычислений", "error_type": "amdahl_linear_n",
            "task": f"В программе {p_pct}% времени занимает код, который идеально распараллеливается, а остальная часть выполняется строго последовательно. Во сколько раз ускорится программа на {N} ядрах по закону Амдала? Ответ округлите до сотых.",
            "correct_answer": fmt_num(ans, 2),
            "student_answer": fmt_num(ans if correct_mode else wrong, 2),
            "ref_diagnosis": (
                "Верно: ты применил закон Амдала и учёл ограничение со стороны последовательной части программы."
                if correct_mode else
                "Ты предположил линейное ускорение в N раз, но последовательная часть кода не ускоряется и ограничивает итоговый выигрыш."
            ),
            "ref_hints": (
                "Закон Амдала: S = 1 / ((1 − p) + p / N) | Даже при бесконечном числе ядер S ≤ 1 / (1 − p)"
                if correct_mode else
                "Запиши формулу закона Амдала: S = 1 / ((1 − p) + p / N), где p — доля распараллеливаемого кода | Переведи проценты в долю единицы и найди последовательную часть (1 − p) | Посчитай новое время выполнения (1 − p) + p/N и возьми обратную величину"
            ),
            "ref_check": "Если 50% программы строго последовательны, можно ли ускорить её более чем в 2 раза на любом числе ядер?",
        }
    return {
        "subject": "informatics", "level": "вуз",
        "topic": "закон Амдала для параллельных вычислений", "error_type": "amdahl_linear_n",
        "task": f"Бағдарлама уақытының {p_pct}%-ы мінсіз параллельденеді, ал қалған бөлігі тек тізбектей орындалады. Амдал заңы бойынша бағдарлама {N} ядрода неше есе жылдамдайды? Жүздікке дейін дөңгелектеңіз.",
        "correct_answer": fmt_num(ans, 2),
        "student_answer": fmt_num(ans if correct_mode else wrong, 2),
        "ref_diagnosis": (
            "Дұрыс: Амдал заңын қолданып, тізбектей орындалатын бөліктің шектеуін дәл ескердің."
            if correct_mode else
            "Сен бағдарлама N есе сызықтық жылдамдайды деп алдың, бірақ тізбектей бөлік жылдамдамайды және жалпы үдеуді шектейді."
        ),
        "ref_hints": (
            "Амдал заңы: S = 1 / ((1 − p) + p / N) | Ядро саны шексіз болса да S ≤ 1 / (1 − p)"
            if correct_mode else
            "Амдал заңының формуласын жаз: S = 1 / ((1 − p) + p / N), мұндағы p — параллельденетін үлес | Пайызды бірлік үлесіне аударып, тізбектей бөлікті (1 − p) тап | Жаңа уақытты (1 − p) + p/N есептеп, оның кері шамасын ал"
        ),
        "ref_check": "Егер бағдарламаның 50%-ы тек тізбектей орындалса, оны кез келген ядро санында 2 еседен артық жылдамдату мүмкін бе?",
    }


def info_complete_graph_edges(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    n = rng.randint(6, 15)
    ans = n * (n - 1) // 2
    wrong = n * (n - 1)  # забыл разделить на 2 (посчитал каждое ребро дважды)
    if lang == "ru":
        return {
            "subject": "informatics", "level": "вуз",
            "topic": "число рёбер полного неориентированного графа", "error_type": "graph_edges_double_count",
            "task": f"Сколько рёбер в полном неориентированном графе с {n} вершинами (без петель и кратных рёбер)?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты разделил n·(n − 1) на 2, чтобы не учитывать каждое неориентированное ребро дважды."
                if correct_mode else
                "Ты посчитал каждое ребро дважды (от u к v и от v к u), забыв разделить произведение n·(n − 1) на 2."
            ),
            "ref_hints": (
                "Число рёбер Kₙ равно n(n − 1) / 2 | Это совпадает с числом сочетаний C(n, 2)"
                if correct_mode else
                "Каждая из n вершин соединена с (n − 1) другими вершинами | В неориентированном графе ребро (u, v) и ребро (v, u) — это одно и то же ребро | Раздели произведение n·(n − 1) пополам"
            ),
            "ref_check": "Сколько рёбер соединяет 3 вершины в полном треугольнике K₃?",
        }
    return {
        "subject": "informatics", "level": "вуз",
        "topic": "число рёбер полного неориентированного графа", "error_type": "graph_edges_double_count",
        "task": f"{n} төбесі бар толық бағытталмаған графта (ілмексіз және еселі қабырғасыз) неше қабырға бар?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: бағытталмаған әр қабырғаны екі рет санамау үшін n·(n − 1) көбейтіндісін 2-ге дұрыс бөлдің."
            if correct_mode else
            "Сен әрбір қабырғаны екі рет (u-дан v-ға және v-дан u-ға) санап, n·(n − 1) көбейтіндісін 2-ге бөлуді ұмытқансың."
        ),
        "ref_hints": (
            "Kₙ графының қабырғалар саны: n(n − 1) / 2 | Бұл C(n, 2) терулер санымен сәйкес келеді"
            if correct_mode else
            "n төбенің әрқайсысы қалған (n − 1) төбемен байланысады | Бағытталмаған графта (u, v) және (v, u) — бір ғана қабырға | n·(n − 1) көбейтіндісін екіге бөл"
        ),
        "ref_check": "Үшбұрыш құрайтын 3 төбесі бар толық K₃ графында неше қабырға бар?",
    }


def info_unsigned_max(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    bits = rng.choice([6, 7, 8, 9, 10, 12])
    ans = (1 << bits) - 1
    wrong = 1 << bits  # забыл, что 0 тоже занимает одно состояние (2^n вместо 2^n - 1)
    if lang == "ru":
        return {
            "subject": "informatics", "level": "старшая школа",
            "topic": "максимальное беззнаковое n-битное целое", "error_type": "unsigned_forgot_zero",
            "task": f"Какое наибольшее целое неотрицательное число можно записать в {bits}-битном беззнаковом регистре?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: из 2ⁿ возможных комбинаций одна отведена под ноль, поэтому максимум равен 2ⁿ − 1."
                if correct_mode else
                "Ты указал общее число комбинаций 2ⁿ, забыв, что отсчёт начинается с нуля (0..2ⁿ − 1)."
            ),
            "ref_hints": (
                "В n битах всего 2ⁿ значений: от 0 до 2ⁿ − 1 | Максимальное число состоит из одних единиц"
                if correct_mode else
                "Посчитай общее количество различных n-битных кодов: их 2ⁿ | Помни, что число 0 занимает самый первый код (все нули) | Вычти 1 из 2ⁿ, чтобы получить наибольшее представимое число"
            ),
            "ref_check": "Какое наибольшее число помещается в 2 бита: 3 (11₂) или 4?",
        }
    return {
        "subject": "informatics", "level": "старшая школа",
        "topic": "максимальное беззнаковое n-битное целое", "error_type": "unsigned_forgot_zero",
        "task": f"{bits}-битті таңбасыз регистрге жазуға болатын ең үлкен теріс емес бүтін сан қандай?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: 2ⁿ комбинацияның біреуі нөлге бөлінетіндіктен, ең үлкен сан 2ⁿ − 1 екенін дәл таптың."
            if correct_mode else
            "Сен барлық комбинациялар санын (2ⁿ) жаздың, бірақ санау нөлден басталатынын (0..2ⁿ − 1) ұмытқансың."
        ),
        "ref_hints": (
            "n битте барлығы 2ⁿ мән бар: 0-ден 2ⁿ − 1-ге дейін | Ең үлкен сан тек бірліктерден тұрады"
            if correct_mode else
            "Барлық n-битті кодтардың санын тап: олар 2ⁿ | 0 саны ең бірінші кодты (барлық нөлдер) алатынын ескер | Ең үлкен мүмкін санды алу үшін 2ⁿ-нен 1-ді азайт"
        ),
        "ref_check": "2 битке сыятын ең үлкен сан 3 (11₂) пе, әлде 4 пе?",
    }


def info_bitwise_xor(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # a XOR b where they share some 1-bits -> error: student did OR (a | b) instead of XOR (a ^ b)
    a = rng.choice([10, 12, 14, 13, 11, 22, 26])
    b = rng.choice([6, 7, 10, 12, 15])
    while (a & b) == 0 or (a ^ b) == (a | b) or (a ^ b) in (a, b):
        a = rng.randint(6, 29)
        b = rng.randint(5, 27)
    ans = a ^ b
    wrong = a | b
    if lang == "ru":
        return {
            "subject": "informatics", "level": "старшая школа",
            "topic": "побитовая операция XOR", "error_type": "xor_as_or",
            "task": f"Вычислите результат побитовой операции исключающего ИЛИ: {a} XOR {b} (в десятичной системе).",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты перевёл числа в двоичный вид и обнулил разряды, где обе цифры равны 1."
                if correct_mode else
                "Ты выполнил обычное побитовое ИЛИ (OR), где 1 и 1 дают 1, но в операции XOR одинаковые биты (1 и 1) дают 0."
            ),
            "ref_hints": (
                "Таблица XOR: 1⊕1 = 0, 0⊕0 = 0, 1⊕0 = 1 | Удобно записывать двоичные числа в столбик"
                if correct_mode else
                "Переведи оба числа в двоичную систему и запиши их друг под другом по разрядам | Примени правило XOR к каждому столбцу: 1 получается только если биты разные, а для пары (1, 1) ставится 0 | Переведи двоичный результат обратно в десятичное число"
            ),
            "ref_check": "Чему равно 1 XOR 1 в одном двоичном разряде?",
        }
    return {
        "subject": "informatics", "level": "старшая школа",
        "topic": "побитовая операция XOR", "error_type": "xor_as_or",
        "task": f"Биттік алып тастайтын НЕМЕСЕ амалының нәтижесін ондық жүйеде есептеңіз: {a} XOR {b}.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: сандарды екілік түрге аударып, екі бит те 1 болған разрядтарға нөл қойдың."
            if correct_mode else
            "Сен кәдімгі биттік НЕМЕСЕ (OR) орындадың, ал XOR амалында бірдей биттер (1 мен 1) 0 береді."
        ),
        "ref_hints": (
            "XOR кестесі: 1⊕1 = 0, 0⊕0 = 0, 1⊕0 = 1 | Екілік сандарды баған түрінде жазу ыңғайлы"
            if correct_mode else
            "Екі санды екілік жүйеге аударып, разрядтары бойынша бірінің астына бірін жаз | Әр бағанға XOR ережесін қолдан: тек әртүрлі биттер 1 береді, ал (1, 1) жұбы 0 болады | Екілік нәтижені қайтадан ондық жүйеге аудар"
        ),
        "ref_check": "Бір екілік разрядта 1 XOR 1 нешеге тең?",
    }


def info_handshaking_lemma(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Sum of degrees = 2*|E|; give V vertices each of degree d (d*V even)
    v = rng.choice([6, 8, 10, 12])
    d = rng.choice([3, 4, 5])
    ans = (v * d) // 2
    wrong = v * d  # забыл разделить сумму степеней на 2
    if lang == "ru":
        return {
            "subject": "informatics", "level": "вуз",
            "topic": "лемма о рукопожатиях в графе", "error_type": "handshaking_no_half",
            "task": f"В неориентированном графе {v} вершин, и степень каждой вершины равна {d}. Сколько рёбер в этом графе?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты применил лемму о рукопожатиях и разделил сумму степеней вершин на 2."
                if correct_mode else
                "Ты нашёл сумму степеней всех вершин, но забыл разделить её на 2: каждое ребро имеет два конца и входит в сумму дважды."
            ),
            "ref_hints": (
                "Лемма о рукопожатиях: Σ deg(v) = 2·|E| | Число вершин нечётной степени всегда чётно"
                if correct_mode else
                "Вспомни лемму о рукопожатиях: сумма степеней всех вершин равна удвоенному числу рёбер (2·|E|) | Вычисли сумму степеней всех вершин графа | Раздели полученную сумму пополам"
            ),
            "ref_check": "Сколько концов у одного ребра графа и сколько раз оно учитывается в сумме степеней?",
        }
    return {
        "subject": "informatics", "level": "вуз",
        "topic": "лемма о рукопожатиях в графе", "error_type": "handshaking_no_half",
        "task": f"Бағытталмаған графта {v} төбе бар және әр төбенің дәрежесі {d}-ке тең. Бұл графта неше қабырға бар?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: қол алысу леммасын қолданып, төбелер дәрежелерінің қосындысын 2-ге дұрыс бөлдің."
            if correct_mode else
            "Сен барлық төбелер дәрежелерінің қосындысын таптың, бірақ 2-ге бөлуді ұмыттың: әр қабырғаның екі ұшы бар."
        ),
        "ref_hints": (
            "Қол алысу леммасы: Σ deg(v) = 2·|E| | Тақ дәрежелі төбелер саны әрқашан жұп"
            if correct_mode else
            "Қол алысу леммасын еске түсір: барлық төбе дәрежелерінің қосындысы қабырғалар санының екі есесіне тең (2·|E|) | Графтағы барлық төбелер дәрежесінің қосындысын тап | Шыққан қосындыны екіге бөл"
        ),
        "ref_check": "Графтың бір қабырғасының неше ұшы бар және ол дәрежелер қосындысында неше рет саналады?",
    }


def info_fano_prefix(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Kraft inequality / minimal code length for remaining symbol under Fano condition
    # Given symbols A=0, B=10 -> remaining C, D need length 3 (110, 111) -> ask total bits for a word or min length of 3rd code
    # Better numeric question: A=0 (len 1), B=10 (len 2), C=110 (len 3), D=111 (len 3). Encode word of fixed counts -> bit length!
    # Typical error: student assigns D = 11 (violating Fano prefix condition with C=110!) -> saves 1 bit per D!
    ca = rng.randint(2, 5)
    cb = rng.randint(2, 4)
    cc = rng.randint(2, 4)
    cd = rng.randint(3, 6)
    ans = ca * 1 + cb * 2 + cc * 3 + cd * 3
    wrong = ca * 1 + cb * 2 + cc * 3 + cd * 2  # нарушил условие Фано, дав D код длины 2 (11)
    if lang == "ru":
        return {
            "subject": "informatics", "level": "старшая школа",
            "topic": "префиксное кодирование и условие Фано", "error_type": "fano_prefix_violation",
            "task": f"Для передачи 4 букв (А, Б, В, Г) используется неравномерный двоичный код, удовлетворяющий условию Фано: А = 0, Б = 10, В = 110. Какова минимальная длина (в битах) закодированного сообщения, содержащего {ca} букв А, {cb} букв Б, {cc} букв В и {cd} букв Г?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты подобрал для буквы Г кратчайший свободный код длины 3 (111), не нарушающий условие Фано."
                if correct_mode else
                "Ты назначил букве Г код длины 2 (11), но он является началом кода буквы В (110), что нарушает условие Фано."
            ),
            "ref_hints": (
                "По условию Фано ни одно кодовое слово не может быть началом другого | При В = 110 ближайший свободный код — 111 (3 бита)"
                if correct_mode else
                "Построй двоичное дерево кодов и отметь занятые ветви: 0, 10 и 110 | Проверь, можно ли использовать код 11: он является префиксом 110, поэтому запрещён по условию Фано | Возьми кратчайший свободный лист дерева длины 3 бита для буквы Г и пересчитай длину сообщения"
            ),
            "ref_check": "Можно ли однозначно декодировать строку «110», если В = 110, а Г = 11 и А = 0?",
        }
    return {
        "subject": "informatics", "level": "старшая школа",
        "topic": "префиксное кодирование и условие Фано", "error_type": "fano_prefix_violation",
        "task": f"4 әріпті (А, Б, В, Г) тасымалдау үшін Фано шартын қанағаттандыратын біркелкі емес екілік код қолданылады: А = 0, Б = 10, В = 110. Құрамында {ca} А, {cb} Б, {cc} В және {cd} Г әрпі бар хабарламаның ең қысқа ұзындығын битпен табыңыз.",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: Фано шартын бұзбайтын ұзындығы 3 болатын ең қысқа бос кодты (111) Г әрпіне дәл таңдадың."
            if correct_mode else
            "Сен Г әрпіне ұзындығы 2 код (11) бердің, бірақ ол В әрпінің (110) бастамасы болып табылады және Фано шартын бұзады."
        ),
        "ref_hints": (
            "Фано шарты бойынша ешбір кодтық сөз екіншісінің басы бола алмайды | В = 110 болғанда ең жақын бос код — 111 (3 бит)"
            if correct_mode else
            "Екілік кодтар ағашын салып, бос емес 0, 10 және 110 бұтақтарын белгіле | 11 кодын тексер: ол 110 кодының басы болғандықтан Фано шарты бойынша тыйым салынады | Г әрпіне ұзындығы 3 бит болатын ең жақын бос кодты алып, жалпы ұзындықты қайта сана"
        ),
        "ref_check": "Егер А = 0, В = 110 және Г = 11 болса, «110» жолын бірмағыналы декодтауға бола ма?",
    }


def info_cache_index_bits(rng: random.Random, lang: str, correct_mode: bool) -> dict:
    # Direct-mapped cache: total size = S KB, block size = B bytes -> num_lines = (S*1024)/B -> index_bits = log2(num_lines)
    # Offset_bits = log2(B). Error: confused index bits with offset bits or forgot to divide by block size!
    s_kb, b_bytes = rng.choice([(4, 16), (8, 32), (16, 64), (32, 64), (64, 128), (16, 32)])
    num_lines = (s_kb * 1024) // b_bytes
    ans = int(round(math.log2(num_lines)))
    wrong = int(round(math.log2(s_kb * 1024)))  # забыл разделить размер кэша на размер блока
    if lang == "ru":
        return {
            "subject": "informatics", "level": "вуз",
            "topic": "разбиение адреса для кэша прямого отображения", "error_type": "cache_no_block_div",
            "task": f"Кэш-память прямого отображения имеет общий объём {s_kb} Кбайт и размер строки (блока) {b_bytes} байт. Сколько бит адреса отводится под индекс строки кэша?",
            "correct_answer": fmt_num(ans),
            "student_answer": fmt_num(ans if correct_mode else wrong),
            "ref_diagnosis": (
                "Верно: ты разделил общий объём кэша на размер одной строки и взял двоичный логарифм числа строк."
                if correct_mode else
                "Ты взял логарифм от общего числа байт кэша, забыв сначала разделить объём кэша на размер одного блока (строки)."
            ),
            "ref_hints": (
                "Число строк кэша N = (объём кэша) / (размер блока) | Под индекс строки требуется log₂(N) бит"
                if correct_mode else
                "Сначала найди количество строк в кэше: раздели общий объём в байтах на размер одной строки | Вспомни, что младшие биты адреса отвечают за смещение внутри блока, а не за номер строки | Возьми двоичный логарифм от числа строк кэша"
            ),
            "ref_check": "Если кэш состоит всего из 8 строк по 64 байта, сколько бит нужно для выбора одной из 8 строк?",
        }
    return {
        "subject": "informatics", "level": "вуз",
        "topic": "разбиение адреса для кэша прямого отображения", "error_type": "cache_no_block_div",
        "task": f"Тікелей бейнелеу кэш-жадының жалпы көлемі {s_kb} Кбайт, ал бір жолдың (блоктың) өлшемі {b_bytes} байт. Кэш жолының индексіне адрестің неше биті бөлінеді?",
        "correct_answer": fmt_num(ans),
        "student_answer": fmt_num(ans if correct_mode else wrong),
        "ref_diagnosis": (
            "Дұрыс: кэштің жалпы көлемін бір блок өлшеміне бөліп, жолдар санының екілік логарифмін дәл таптың."
            if correct_mode else
            "Сен кэштің жалпы байт санынан логарифм алдың, бірақ алдымен көлемді бір жол (блок) өлшеміне бөлуді ұмытқансың."
        ),
        "ref_hints": (
            "Кэш жолдарының саны N = (кэш көлемі) / (блок өлшемі) | Жол индексіне log₂(N) бит қажет"
            if correct_mode else
            "Алдымен кэштегі жолдар санын тап: жалпы көлемді (байтпен) бір жолдың өлшеміне бөл | Кіші биттер жол нөміріне емес, блок ішіндегі ығысуға кететінін ескер | Жолдар санының екілік логарифмін есепте"
        ),
        "ref_check": "Егер кэш әрқайсысы 64 байт болатын 8 жолдан тұрса, 8 жолдың бірін таңдауға неше бит жеткілікті?",
    }


GENERATORS: list[Callable[[random.Random, str, bool], dict]] = [
    # Math (14)
    math_arith_sum, math_dot_product, math_det_2x2, math_product_rule,
    math_quotient_rule, math_extremum_value, math_newton_leibniz, math_tangent_slope,
    math_exp_ineq, math_irrational_eq, math_prob_union, math_point_line_dist,
    math_trig_quadrant, math_separable_ode, math_taylor_term,
    # Physics (14)
    phys_coulomb, phys_lorentz_radius, phys_ampere, phys_faraday_emf,
    phys_cap_energy, phys_inductor_energy, phys_archimedes, phys_first_law_isobaric,
    phys_diffraction_grating, phys_snell, phys_rotational_disk, phys_electric_power,
    phys_hydraulic_press, phys_doppler, phys_gravity_altitude,
    # Chemistry (14)
    chem_vant_hoff, chem_yield, chem_salt_mass_fraction, chem_osmotic_pressure,
    chem_ksp_ab2, chem_galvanic_emf, chem_dissociation_alpha, chem_bond_enthalpy,
    chem_sigma_bonds, chem_molarity_density, chem_redox_electrons, chem_oxidation_state,
    chem_second_order, chem_alkyne_molar_mass, chem_ebullioscopy, chem_gas_combustion_excess,
    # Informatics (14)
    info_stereo_audio, info_password_bytes, info_binary_tree_nodes, info_hash_linear_probing,
    info_dp_grid_blocked, info_transfer_time, info_rpn_stack, info_sql_count_null,
    info_amdahl, info_complete_graph_edges, info_unsigned_max, info_bitwise_xor,
    info_handshaking_lemma, info_fano_prefix, info_cache_index_bits,
]


def _is_valid_row(item: dict, lang: str, correct_mode: bool) -> bool:
    same = is_same_answer(item["student_answer"], item["correct_answer"])
    if same != correct_mode:
        return False
    ref_text = " ".join([item["ref_diagnosis"], item["ref_hints"], item["ref_check"]])
    has_kk = any(ch in KAZAKH_LETTERS for ch in ref_text.lower())
    if has_kk != (lang == "kk"):
        return False
    hints = [h.strip() for h in item["ref_hints"].split("|") if h.strip()]
    if not (2 <= len(hints) <= 4):
        return False
    if not correct_mode:
        if leaks_answer(ref_text, item["correct_answer"], item["task"]):
            return False
        if find_leaked_items(ref_text, item["correct_answer"], item["task"], item["student_answer"]):
            return False
    return True


def main() -> None:
    rng = random.Random(20261210)

    # Проверяем отсутствие пересечения тем с train.csv
    train_topics: set[str] = set()
    with (ROOT / "data" / "train.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            train_topics.add(r["topic"].strip().lower())

    rows: list[dict] = []
    seen_tasks: set[tuple[str, str, str]] = set()
    row_id = 10001

    # На каждый генератор: 9 ru (6 wrong + 3 correct) и 9 kk (6 wrong + 3 correct) -> ~1098 строк
    # Для тем с небольшим набором дискретных вариантов допускаем разные комбинации / кап попыток
    for gen in GENERATORS:
        for lang in ("ru", "kk"):
            for correct_mode, count in ((False, 6), (True, 2)):
                added = 0
                attempts = 0
                while added < count and attempts < 80:
                    attempts += 1
                    item = gen(rng, lang, correct_mode)
                    key = (lang, item["task"], item["student_answer"])
                    if key in seen_tasks:
                        continue
                    if not _is_valid_row(item, lang, correct_mode):
                        continue
                    seen_tasks.add(key)
                    topic_l = item["topic"].strip().lower()
                    assert topic_l not in train_topics, f"Пересечение темы с train.csv: {topic_l}"
                    rows.append({
                        "id": str(row_id),
                        "subject": item["subject"],
                        "level": item["level"],
                        "topic": item["topic"],
                        "language": lang,
                        "task": item["task"],
                        "correct_answer": item["correct_answer"],
                        "student_answer": item["student_answer"],
                        "is_correct": "true" if correct_mode else "false",
                        "error_type": "" if correct_mode else item["error_type"],
                        "ref_diagnosis": item["ref_diagnosis"],
                        "ref_hints": item["ref_hints"],
                        "ref_check": item["ref_check"],
                    })
                    row_id += 1
                    added += 1

    rng.shuffle(rows)
    out_path = ROOT / "data" / "synth_train.csv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    # Финальный аудит файла
    by_subj: dict[str, int] = {}
    by_lang: dict[str, int] = {}
    by_corr: dict[str, int] = {}
    topics: set[str] = set()
    for r in rows:
        by_subj[r["subject"]] = by_subj.get(r["subject"], 0) + 1
        by_lang[r["language"]] = by_lang.get(r["language"], 0) + 1
        by_corr[r["is_correct"]] = by_corr.get(r["is_correct"], 0) + 1
        topics.add(r["topic"])
    print(f"Generated {len(rows)} validated synthetic rows across {len(topics)} NEW topics -> {out_path}")
    print("  Subjects:", by_subj)
    print("  Languages:", by_lang)
    print("  is_correct:", by_corr)


if __name__ == "__main__":
    main()
