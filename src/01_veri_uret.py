# -*- coding: utf-8 -*-
"""
Polynomial Long Division
01_veri_uret.py

Amaç:
- Küçük Transformer için polinom uzun bölme verisi üretmek.
- Train / validation / ID-test / OOD-test setlerini AYRI tutmak.
- Sadece son cevabı değil, uzun bölmenin ara adımlarını da kaydetmek.
- Sonraki mekanistik analizlerde "model hangi ara durumu temsil ediyor?" sorusuna
  bakabilmek için her adımı saklamak.

İlk deney bilinçli olarak basit tutuluyor:
- Değişken: x
- Bölen: monik lineer polinom, ör. x+2 veya x-3
- Train: bölüm derecesi 1-3  -> bölünen yaklaşık derece 2-4
- OOD test: bölüm derecesi 4-5 -> bölünen yaklaşık derece 5-6
- Katsayılar: küçük tam sayılar
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import sympy as sp


# ============================================================
# 1) AYARLAR
# ============================================================

SEED = 42
random.seed(SEED)

OUT_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_TRAIN = 20_000
N_VAL = 2_000
N_TEST_ID = 2_000
N_TEST_OOD = 2_000

COEFF_MIN = -5
COEFF_MAX = 5

x = sp.Symbol("x")


# ============================================================
# 2) YARDIMCI FONKSİYONLAR
# ============================================================

def nonzero_randint(lo: int, hi: int) -> int:
    """0 olmayan rastgele tam sayı."""
    while True:
        n = random.randint(lo, hi)
        if n != 0:
            return n


def canonical(expr: sp.Expr) -> str:
    """
    Polinomu tek ve tutarlı ASCII biçimine getirir.

    Örnek:
        x**3 + 2*x**2 - 5*x + 6
    ->
        x^3+2*x^2-5*x+6
    """
    expr = sp.expand(expr)

    if expr == 0:
        return "0"

    poly = sp.Poly(expr, x, domain="ZZ")
    terms = []

    for (power,), coeff in poly.terms():
        c = int(coeff)

        if power == 0:
            body = str(abs(c))
        elif power == 1:
            if abs(c) == 1:
                body = "x"
            else:
                body = f"{abs(c)}*x"
        else:
            if abs(c) == 1:
                body = f"x^{power}"
            else:
                body = f"{abs(c)}*x^{power}"

        sign = "-" if c < 0 else "+"
        terms.append((sign, body))

    if not terms:
        return "0"

    first_sign, first_body = terms[0]
    out = ("" if first_sign == "+" else "-") + first_body

    for sign, body in terms[1:]:
        out += sign + body

    return out


def random_polynomial(
    degree: int,
    coeff_min: int = COEFF_MIN,
    coeff_max: int = COEFF_MAX,
) -> sp.Expr:
    """
    Tam olarak verilen derecede rastgele polinom üretir.
    Baş katsayı sıfır olamaz.
    """
    leading = nonzero_randint(coeff_min, coeff_max)

    expr = leading * x**degree

    for p in range(degree - 1, -1, -1):
        expr += random.randint(coeff_min, coeff_max) * x**p

    return sp.expand(expr)


def make_divisor() -> sp.Expr:
    """
    İlk deneyde bölen monik lineer:
        x + b
    b = 0 kullanmıyoruz; görev biraz daha anlamlı olsun.
    """
    b = nonzero_randint(COEFF_MIN, COEFF_MAX)
    return x + b


def polynomial_long_division_steps(
    dividend: sp.Expr,
    divisor: sp.Expr,
) -> Tuple[sp.Expr, sp.Expr, List[Dict[str, str]]]:
    """
    Uzun bölmeyi adım adım yapar.

    Her adımda:
    - mevcut kalan
    - baş terim bölme işlemi
    - bölümün yeni terimi
    - çıkarılacak polinom
    - çıkarma sonrası yeni kalan

    kaydedilir.
    """
    dividend = sp.expand(dividend)
    divisor = sp.expand(divisor)

    divisor_poly = sp.Poly(divisor, x, domain="ZZ")
    current = sp.expand(dividend)
    quotient = sp.Integer(0)
    steps: List[Dict[str, str]] = []

    step_no = 1

    while current != 0:
        current_poly = sp.Poly(current, x, domain="ZZ")

        if current_poly.degree() < divisor_poly.degree():
            break

        lead_current_coeff = current_poly.LC()
        lead_current_degree = current_poly.degree()

        lead_divisor_coeff = divisor_poly.LC()
        lead_divisor_degree = divisor_poly.degree()

        coeff_ratio = sp.Rational(lead_current_coeff, lead_divisor_coeff)
        degree_diff = lead_current_degree - lead_divisor_degree

        q_term = sp.expand(coeff_ratio * x**degree_diff)

        # İlk deneyde tam sayı katsayılı bölüm istiyoruz.
        if not sp.Poly(q_term, x).all_coeffs()[0].is_integer:
            raise ValueError("Tam sayı olmayan bölüm terimi oluştu.")

        subtract_poly = sp.expand(q_term * divisor)
        next_current = sp.expand(current - subtract_poly)

        steps.append(
            {
                "step": step_no,
                "current": canonical(current),
                "leading_dividend_term": canonical(
                    lead_current_coeff * x**lead_current_degree
                ),
                "leading_divisor_term": canonical(
                    lead_divisor_coeff * x**lead_divisor_degree
                ),
                "quotient_term": canonical(q_term),
                "subtract": canonical(subtract_poly),
                "next_remainder": canonical(next_current),
            }
        )

        quotient = sp.expand(quotient + q_term)
        current = next_current
        step_no += 1

    remainder = sp.expand(current)

    # SymPy ile güvenlik doğrulaması
    q_check, r_check = sp.div(dividend, divisor, domain=sp.ZZ)

    if sp.expand(quotient - q_check) != 0:
        raise AssertionError("Bölüm doğrulaması başarısız.")
    if sp.expand(remainder - r_check) != 0:
        raise AssertionError("Kalan doğrulaması başarısız.")

    return sp.expand(quotient), sp.expand(remainder), steps


def make_example(
    quotient_degree_min: int,
    quotient_degree_max: int,
) -> Dict:
    """
    Önce divisor + quotient + remainder seçiyoruz.
    Sonra:
        dividend = divisor * quotient + remainder

    Böylece ground truth baştan kesin olarak biliniyor.
    """
    divisor = make_divisor()

    q_degree = random.randint(quotient_degree_min, quotient_degree_max)
    quotient_true = random_polynomial(q_degree)

    # Lineer bölen için kalan sabittir.
    # Yaklaşık %20 olasılıkla tam bölünsün.
    if random.random() < 0.20:
        remainder_true = sp.Integer(0)
    else:
        remainder_true = sp.Integer(
            random.randint(COEFF_MIN, COEFF_MAX)
        )

    dividend = sp.expand(divisor * quotient_true + remainder_true)

    quotient, remainder, steps = polynomial_long_division_steps(
        dividend, divisor
    )

    assert sp.expand(quotient - quotient_true) == 0
    assert sp.expand(remainder - remainder_true) == 0

    dividend_s = canonical(dividend)
    divisor_s = canonical(divisor)
    quotient_s = canonical(quotient)
    remainder_s = canonical(remainder)

    # Modelin daha sonra göreceği biçim.
    input_text = f"DIV({dividend_s},{divisor_s})"
    target_text = f"Q={quotient_s};R={remainder_s}"

    # Ara adımları ayrıca tek satır metin olarak da saklıyoruz.
    step_parts = []
    for s in steps:
        step_parts.append(
            f"S{s['step']}:"
            f"CUR={s['current']};"
            f"QT={s['quotient_term']};"
            f"SUB={s['subtract']};"
            f"NEXT={s['next_remainder']}"
        )
    target_steps_text = "|".join(step_parts)

    return {
        "input_text": input_text,
        "target_text": target_text,
        "dividend": dividend_s,
        "divisor": divisor_s,
        "quotient": quotient_s,
        "remainder": remainder_s,
        "quotient_degree": int(sp.Poly(quotient, x).degree()),
        "dividend_degree": int(sp.Poly(dividend, x).degree()),
        "num_steps": len(steps),
        "target_steps_text": target_steps_text,
        "steps": steps,
    }


def example_signature(ex: Dict) -> str:
    """Train/test arasında aynı sorunun tekrarlanmasını engeller."""
    return ex["input_text"]


def generate_unique_examples(
    n: int,
    quotient_degree_min: int,
    quotient_degree_max: int,
    used_signatures: set,
) -> List[Dict]:
    rows = []

    while len(rows) < n:
        ex = make_example(
            quotient_degree_min=quotient_degree_min,
            quotient_degree_max=quotient_degree_max,
        )

        sig = example_signature(ex)

        if sig in used_signatures:
            continue

        used_signatures.add(sig)
        rows.append(ex)

        if len(rows) % 1000 == 0 or len(rows) == n:
            print(f"  {len(rows):>6}/{n} örnek üretildi")

    return rows


# ============================================================
# 3) DOSYAYA YAZMA
# ============================================================

CSV_COLUMNS = [
    "input_text",
    "target_text",
    "dividend",
    "divisor",
    "quotient",
    "remainder",
    "quotient_degree",
    "dividend_degree",
    "num_steps",
    "target_steps_text",
]


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: List[Dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: row[k] for k in CSV_COLUMNS})


def save_split(name: str, rows: List[Dict]) -> None:
    write_jsonl(OUT_DIR / f"{name}.jsonl", rows)
    write_csv(OUT_DIR / f"{name}.csv", rows)


# ============================================================
# 4) ANA PROGRAM
# ============================================================

def main() -> None:
    print("=" * 72)
    print("POLİNOM UZUN BÖLME VERİ ÜRETİCİSİ")
    print("=" * 72)
    print(f"Seed: {SEED}")
    print(f"Çıktı klasörü: {OUT_DIR}")
    print()

    used_signatures = set()

    print("[1/4] TRAIN üretiliyor — quotient degree 1-3")
    train_rows = generate_unique_examples(
        N_TRAIN, 1, 3, used_signatures
    )

    print("\n[2/4] VALIDATION üretiliyor — quotient degree 1-3")
    val_rows = generate_unique_examples(
        N_VAL, 1, 3, used_signatures
    )

    print("\n[3/4] TEST-ID üretiliyor — quotient degree 1-3")
    test_id_rows = generate_unique_examples(
        N_TEST_ID, 1, 3, used_signatures
    )

    print("\n[4/4] TEST-OOD üretiliyor — quotient degree 4-5")
    test_ood_rows = generate_unique_examples(
        N_TEST_OOD, 4, 5, used_signatures
    )

    save_split("train", train_rows)
    save_split("val", val_rows)
    save_split("test_id", test_id_rows)
    save_split("test_ood", test_ood_rows)

    metadata = {
        "seed": SEED,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "test_id_examples": len(test_id_rows),
        "test_ood_examples": len(test_ood_rows),
        "train_quotient_degree": [1, 3],
        "test_id_quotient_degree": [1, 3],
        "test_ood_quotient_degree": [4, 5],
        "coeff_range": [COEFF_MIN, COEFF_MAX],
        "divisor_type": "monic linear x+b",
        "task": "polynomial long division",
        "target_format": "Q=<quotient>;R=<remainder>",
    }

    (OUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("VERİ ÜRETİMİ TAMAMLANDI")
    print("=" * 72)

    sample = train_rows[0]

    print("\nÖRNEK SORU:")
    print(" ", sample["input_text"])

    print("\nHEDEF:")
    print(" ", sample["target_text"])

    print("\nARA ADIMLAR:")
    for step in sample["steps"]:
        print(
            f"  Adım {step['step']}: "
            f"{step['current']}  -> "
            f"bölüm terimi {step['quotient_term']}  -> "
            f"çıkar {step['subtract']}  -> "
            f"kalan {step['next_remainder']}"
        )

    print("\nOluşturulan dosyalar:")
    for p in sorted(OUT_DIR.iterdir()):
        print(" ", p.name)


if __name__ == "__main__":
    main()
