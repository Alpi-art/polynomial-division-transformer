from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
DATA = ROOT / "data"
OUT = ROOT / "constrained_subset_family"
OUT.mkdir(parents=True, exist_ok=True)

ID_FILE = DATA / "test_id.csv"
OOD_FILE = DATA / "test_ood.csv"


# ------------------------------------------------------------
# 1) Veri okuma
# ------------------------------------------------------------

def read_csv_flexible(path: Path, split: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Bulunamadı: {path}")

    df = pd.read_csv(path)

    # Soru kolonu tahmini
    candidates = ["question", "prompt", "input", "text", "soru"]
    q_col = None
    for c in candidates:
        if c in df.columns:
            q_col = c
            break

    if q_col is None:
        # İlk metinsel kolon
        for c in df.columns:
            if df[c].dtype == object:
                q_col = c
                break

    if q_col is None:
        raise ValueError(f"Soru kolonu bulunamadı. Kolonlar: {list(df.columns)}")

    out = pd.DataFrame()
    out["split"] = split
    out["source_row"] = np.arange(len(df))
    out["question"] = df[q_col].astype(str)

    # Varsa cevap kolonunu da taşı
    for ans_col in ["answer", "target", "output", "cevap"]:
        if ans_col in df.columns:
            out["answer"] = df[ans_col].astype(str)
            break

    return out


id_df = read_csv_flexible(ID_FILE, "ID")
ood_df = read_csv_flexible(OOD_FILE, "OOD")

# Şimdilik eşit örnek sayısı: 100 ID + 100 OOD
N_ID = min(100, len(id_df))
N_OOD = min(100, len(ood_df))

id_df = id_df.sample(N_ID, random_state=11).reset_index(drop=True)
ood_df = ood_df.sample(N_OOD, random_state=11).reset_index(drop=True)

df = pd.concat([id_df, ood_df], ignore_index=True)


# ------------------------------------------------------------
# 2) Polinom / soru özellikleri
# ------------------------------------------------------------

def extract_ints(s: str):
    return [int(x) for x in re.findall(r"-?\d+", s)]

def normalize(s: str) -> str:
    return s.replace("−", "-").replace("–", "-").replace("^", "**")

def get_degree_hint(s: str) -> int:
    """
    Ham metinden yaklaşık derece çıkarır.
    x**3, x^3, x3 gibi varyasyonlara toleranslı.
    """
    t = normalize(s)

    degs = []
    for m in re.finditer(r"x\s*\*\*\s*(\d+)", t):
        degs.append(int(m.group(1)))

    for m in re.finditer(r"x\s*\^\s*(\d+)", s):
        degs.append(int(m.group(1)))

    # x var ama üs yoksa derece en az 1
    if re.search(r"\bx\b", s) or "x" in s:
        degs.append(1)

    return max(degs) if degs else 0

def split_question_parts(q: str):
    """
    Soru metnini bölünen/bölen tarafı gibi iki parçaya ayırmaya çalışır.
    Kesin parser değil; teşhis için kaba yapı çıkarıyor.
    """
    q0 = q.strip()

    # Önce virgül/semicolon dene
    parts = re.split(r"[,;|]", q0)
    parts = [p.strip() for p in parts if p.strip()]

    if len(parts) >= 2:
        return parts[0], parts[1]

    # "by", "ile", "/" gibi ayraçlar
    parts = re.split(r"\bby\b|\bile\b|\/", q0, flags=re.IGNORECASE)
    parts = [p.strip() for p in parts if p.strip()]

    if len(parts) >= 2:
        return parts[0], parts[1]

    return q0, ""

def first_x_position(s: str):
    i = s.find("x")
    return i if i >= 0 else None

def digit_features(nums):
    if not nums:
        return {
            "has_negative": 0,
            "has_zero": 0,
            "has_large_coeff": 0,
            "coeff_count_high": 0,
            "coeff_abs_sum_high": 0,
            "max_abs_coeff_high": 0,
        }

    abs_nums = [abs(x) for x in nums]
    return {
        "has_negative": int(any(x < 0 for x in nums)),
        "has_zero": int(any(x == 0 for x in nums)),
        "has_large_coeff": int(any(abs(x) >= 10 for x in nums)),
        "coeff_count_high": int(len(nums) >= 6),
        "coeff_abs_sum_high": int(sum(abs_nums) >= 25),
        "max_abs_coeff_high": int(max(abs_nums) >= 8),
    }

def feature_bits(q: str):
    left, right = split_question_parts(q)
    nums = extract_ints(q)

    deg_all = get_degree_hint(q)
    deg_left = get_degree_hint(left)
    deg_right = get_degree_hint(right)

    left_x = first_x_position(left)
    right_x = first_x_position(right)

    # A/B: daha önce konuştuğumuz role ilişkisini ham sorudan kaba işaretliyoruz.
    # A: bölünen taraf ve bölen taraf ikisi de x içeriyor mu?
    # B: iki tarafta da sayı/katsayı izi var mı?
    A = int(("x" in left) and ("x" in right))
    B = int(bool(extract_ints(left)) and bool(extract_ints(right)))

    # C/D/E/F...: problemin yapısal kısıtları
    bits = {
        "A_both_sides_have_x": A,
        "B_both_sides_have_number": B,
        "C_degree_ge_3": int(deg_all >= 3),
        "D_degree_gap_ge_2": int((deg_left - deg_right) >= 2),
        "E_right_has_x": int("x" in right),
        "F_left_x_before_right_x": int(left_x is not None and right_x is not None and left_x <= right_x),
    }

    bits.update(digit_features(nums))

    # Daha okunur yardımcı değerler
    aux = {
        "left": left,
        "right": right,
        "degree_all": deg_all,
        "degree_left": deg_left,
        "degree_right": deg_right,
        "degree_gap": deg_left - deg_right,
        "number_count": len(nums),
        "coeff_abs_sum": sum(abs(x) for x in nums) if nums else 0,
        "max_abs_coeff": max([abs(x) for x in nums]) if nums else 0,
    }

    return bits, aux

BIT_NAMES = [
    "A_both_sides_have_x",
    "B_both_sides_have_number",
    "C_degree_ge_3",
    "D_degree_gap_ge_2",
    "E_right_has_x",
    "F_left_x_before_right_x",
    "has_negative",
    "has_zero",
    "has_large_coeff",
    "coeff_count_high",
    "coeff_abs_sum_high",
    "max_abs_coeff_high",
]

rows = []

for _, r in df.iterrows():
    bits, aux = feature_bits(r["question"])
    sig = "".join(str(bits[b]) for b in BIT_NAMES)
    subset = "{" + ", ".join([b.split("_")[0] for b in BIT_NAMES if bits[b] == 1]) + "}"

    row = {
        "split": r["split"],
        "source_row": int(r["source_row"]),
        "question": r["question"],
        "signature": sig,
        "subset": subset,
        "ones_count": sum(bits.values()),
    }

    for b in BIT_NAMES:
        row[b] = bits[b]

    row.update(aux)
    rows.append(row)

feat = pd.DataFrame(rows)


# ------------------------------------------------------------
# 3) ID küme ailesi ve OOD dışarıda mı?
# ------------------------------------------------------------

id_sigs = set(feat.loc[feat["split"] == "ID", "signature"])
ood_sigs = set(feat.loc[feat["split"] == "OOD", "signature"])

def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b))

def min_hamming_to_family(sig: str, family: set[str]) -> int:
    if not family:
        return len(sig)
    return min(hamming(sig, s) for s in family)

feat["seen_in_id_family"] = feat["signature"].apply(lambda s: int(s in id_sigs))
feat["min_hamming_to_id_family"] = feat["signature"].apply(lambda s: min_hamming_to_family(s, id_sigs))


# ------------------------------------------------------------
# 4) Özet tablolar
# ------------------------------------------------------------

summary_rows = []

for split in ["ID", "OOD"]:
    sub = feat[feat["split"] == split]
    summary_rows.append({
        "split": split,
        "n_examples": len(sub),
        "unique_signatures": sub["signature"].nunique(),
        "seen_in_id_family_count": int(sub["seen_in_id_family"].sum()),
        "seen_in_id_family_rate": float(sub["seen_in_id_family"].mean()),
        "unseen_from_id_family_count": int((1 - sub["seen_in_id_family"]).sum()),
        "unseen_from_id_family_rate": float((1 - sub["seen_in_id_family"]).mean()),
        "mean_min_hamming_to_id": float(sub["min_hamming_to_id_family"].mean()),
        "max_min_hamming_to_id": int(sub["min_hamming_to_id_family"].max()),
        "mean_ones_count": float(sub["ones_count"].mean()),
    })

summary = pd.DataFrame(summary_rows)

signature_summary = (
    feat.groupby(["split", "signature", "subset"])
    .size()
    .reset_index(name="count")
    .sort_values(["split", "count"], ascending=[True, False])
)

# ID/OOD ortak ve ayrık imzalar
family_rows = []
for sig in sorted(id_sigs | ood_sigs):
    family_rows.append({
        "signature": sig,
        "subset": feat.loc[feat["signature"] == sig, "subset"].iloc[0],
        "in_id": int(sig in id_sigs),
        "in_ood": int(sig in ood_sigs),
        "id_count": int(((feat["split"] == "ID") & (feat["signature"] == sig)).sum()),
        "ood_count": int(((feat["split"] == "OOD") & (feat["signature"] == sig)).sum()),
        "min_hamming_to_id": min_hamming_to_family(sig, id_sigs),
    })

family = pd.DataFrame(family_rows).sort_values(
    ["in_id", "in_ood", "ood_count", "id_count"],
    ascending=[False, False, False, False]
)

# A/B özel kırılımı
ab_summary = (
    feat.assign(AB=feat["A_both_sides_have_x"].astype(str) + feat["B_both_sides_have_number"].astype(str))
    .groupby(["split", "AB"])
    .size()
    .reset_index(name="count")
)

ab_summary["rate"] = ab_summary.groupby("split")["count"].transform(lambda x: x / x.sum())


# ------------------------------------------------------------
# 5) Kaydet
# ------------------------------------------------------------

feat.to_csv(OUT / "example_level_subset_signatures.csv", index=False)
summary.to_csv(OUT / "subset_family_summary.csv", index=False)
signature_summary.to_csv(OUT / "signature_summary.csv", index=False)
family.to_csv(OUT / "id_ood_signature_family.csv", index=False)
ab_summary.to_csv(OUT / "ab_summary.csv", index=False)

manifest = {
    "root": str(ROOT),
    "out": str(OUT),
    "id_file": str(ID_FILE),
    "ood_file": str(OOD_FILE),
    "n_id": int(N_ID),
    "n_ood": int(N_OOD),
    "bit_names": BIT_NAMES,
}

(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------
# 6) Grafikler
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))
for split, color in [("ID", "tab:blue"), ("OOD", "tab:orange")]:
    sub = feat[feat["split"] == split]
    counts = sub["min_hamming_to_id_family"].value_counts().sort_index()
    plt.bar(
        [x + (-0.18 if split == "ID" else 0.18) for x in counts.index],
        counts.values,
        width=0.35,
        label=split,
        color=color,
        alpha=0.85,
    )

plt.title("ID Ailesine En Yakın Hamming Mesafesi")
plt.xlabel("En yakın ID alt-kümesine bit uzaklığı")
plt.ylabel("Örnek sayısı")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "hamming_to_id_family.png", dpi=180)
plt.close()


pivot = ab_summary.pivot(index="AB", columns="split", values="rate").fillna(0)
pivot = pivot.reindex(["00", "01", "10", "11"]).fillna(0)

plt.figure(figsize=(7, 5))
x = np.arange(len(pivot.index))
w = 0.35
plt.bar(x - w/2, pivot.get("ID", 0), width=w, label="ID", color="tab:blue")
plt.bar(x + w/2, pivot.get("OOD", 0), width=w, label="OOD", color="tab:orange")
plt.xticks(x, pivot.index)
plt.title("A/B Alt Küme Dağılımı")
plt.xlabel("A/B durumu")
plt.ylabel("Oran")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "ab_distribution.png", dpi=180)
plt.close()


# ------------------------------------------------------------
# 7) Konsol çıktısı
# ------------------------------------------------------------

print("=" * 78)
print("11 KISITLI ALT KÜME AİLESİ")
print("=" * 78)
print("ID örnek :", N_ID)
print("OOD örnek:", N_OOD)
print("Bit sayısı:", len(BIT_NAMES))
print()

print("ÖZET")
print(summary.to_string(index=False))
print()

ood = feat[feat["split"] == "OOD"]
ood_unseen = ood[ood["seen_in_id_family"] == 0]

print("OOD ID ailesi DIŞINDA kalan örnek sayısı:", len(ood_unseen), "/", len(ood))
if len(ood_unseen):
    print()
    print("İlk 10 dış örnek:")
    cols = ["source_row", "signature", "subset", "min_hamming_to_id_family", "question"]
    print(ood_unseen[cols].head(10).to_string(index=False))

print()
print("A/B dağılımı")
print(ab_summary.to_string(index=False))

print()
print("Çıktı klasörü:", OUT)
print("Üretilen dosyalar:")
for p in sorted(OUT.iterdir()):
    print(" ", p.name)
