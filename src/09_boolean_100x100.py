# -*- coding: utf-8 -*-
"""
PolyDiv Polynomial Division
09_boolean_100x100.py

100 ID + 100 OOD örnek üzerinde rol-eşlenmiş Boolean alt-uzay testi.

Drive'dan doğrudan çalışır:
  /content/drive/MyDrive/POLY_DIVISION/

Bu yüzden /content/POLY_DIVISION_COLAB klasörü olmasa da çalışabilir.

Analiz:
- best.pt modeli yükler
- 100 ID + 100 OOD örneğin L1 residual 128D temsillerini çıkarır
- bütün bu temsillere ortak PCA(128) fit eder
- PC1-3, PC4-6, ..., PC124-126 => 42 adet 3D alt-uzay
- A ve B rol ilişkilerini tekil pozisyonlarla ölçer

A = dividend içindeki ilk x <-> divisor içindeki x
B = dividend baş katsayısının ilk rakamı <-> divisor sabitinin rakamı

cosine >= 0.80 -> VAR
cosine < 0.80  -> YOK

Her örnek x 42 blok için:
11, 10, 01, 00 sayılır.

Çıktılar:
- aggregate_summary.csv
- per_example_summary.csv
- block_level.csv
- threshold_sensitivity.csv
- boolean_100x100_ID_vs_OOD.png
- manifest.json
"""

from __future__ import annotations

import csv
import json
import random
import sys
import importlib.util
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ============================================================
# 0) AYARLAR / YOLLAR
# ============================================================

ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
MODEL_FILE = ROOT / "02_model.py"
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
OUT = ROOT / "boolean_100x100"
OUT.mkdir(parents=True, exist_ok=True)

N_ID = 100
N_OOD = 100
SEED = 42
THRESHOLD = 0.80
SENSITIVITY = [0.70, 0.80, 0.90]

TARGET_LAYER = 1
TARGET_KEY = "resid_post"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 1) 02_model.py YÜKLE
# ============================================================

if not MODEL_FILE.exists():
    raise FileNotFoundError(
        f"{MODEL_FILE} bulunamadı.\n"
        "Drive'da POLY_DIVISION klasöründe 02_model.py olmalı."
    )

spec = importlib.util.spec_from_file_location("poly_model", MODEL_FILE)
poly_model = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = poly_model
spec.loader.exec_module(poly_model)

TinyPolyTransformer = poly_model.TinyPolyTransformer
ModelConfig = poly_model.ModelConfig
BOS_ID = poly_model.BOS_ID
ANS_ID = poly_model.ANS_ID
encode = poly_model.encode

# ============================================================
# 2) YARDIMCILAR
# ============================================================

def read_csv(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def as_matrix(x):
    a = x.detach().cpu().float().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"2D aktivasyon bekleniyordu, bulunan: {a.shape}")
    return np.asarray(a, dtype=np.float64)

def cosine(a, b, eps=1e-12):
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den < eps:
        return np.nan
    return float(np.dot(a, b) / den)

def state(score, threshold):
    return 1 if score >= threshold else 0

def find_comma(tokens):
    for i, t in enumerate(tokens):
        if t == ",":
            return i
    raise ValueError("Virgül bulunamadı.")

def find_role_positions(tokens):
    """
    DIV ( dividend , divisor )

    A:
      dividend_first_x
      divisor_x

    B:
      dividend_lead_digit
      divisor_const_digit
    """
    comma = find_comma(tokens)
    left_start = 2 if len(tokens) > 2 else 0
    left = list(range(left_start, comma))
    right = list(range(comma + 1, len(tokens)))

    dividend_x = next((i for i in left if tokens[i] == "x"), None)
    divisor_x = next((i for i in right if tokens[i] == "x"), None)

    if dividend_x is None or divisor_x is None:
        raise ValueError("x rolü bulunamadı.")

    dividend_lead_digit = next(
        (i for i in left if i < dividend_x and str(tokens[i]).isdigit()), None
    )
    divisor_const_digit = next(
        (i for i in right if i > divisor_x and str(tokens[i]).isdigit()), None
    )

    roles = {
        "dividend_first_x": dividend_x,
        "divisor_x": divisor_x,
        "dividend_lead_digit": dividend_lead_digit,
        "divisor_const_digit": divisor_const_digit,
    }

    if any(v is None for v in roles.values()):
        raise ValueError(f"Eksik rol: {roles}")

    return roles

@torch.no_grad()
def capture_prompt(model, question):
    ids = [BOS_ID] + encode(question) + [ANS_ID]
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    _, cache = model(x, cache_activations=True)

    tokens = ["<BOS>"] + poly_model.tokenize(question) + ["<ANS>"]
    mat = as_matrix(cache[TARGET_LAYER][TARGET_KEY])

    n = min(len(tokens), len(mat))
    return tokens[:n], mat[:n]

def load_best_model():
    p = CKPT_DIR / "best.pt"
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadı: {p}")

    ckpt = torch.load(p, map_location=DEVICE)

    cfg_dict = ckpt.get("config", {})
    try:
        cfg = ModelConfig(**cfg_dict)
    except Exception:
        cfg = ModelConfig()

    model = TinyPolyTransformer(cfg).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model

# ============================================================
# 3) ÖRNEKLERİ SEÇ
# ============================================================

rng = random.Random(SEED)

id_rows_all = read_csv(DATA_DIR / "test_id.csv")
ood_rows_all = read_csv(DATA_DIR / "test_ood.csv")

id_rows = rng.sample(id_rows_all, N_ID)
ood_rows = rng.sample(ood_rows_all, N_OOD)

model = load_best_model()

print("=" * 78)
print("09 BOOLEAN 100x100")
print("=" * 78)
print("Device:", DEVICE)
print("ID örnek :", len(id_rows))
print("OOD örnek:", len(ood_rows))
print("Checkpoint: best.pt")
print()

# ============================================================
# 4) 200 ÖRNEKTEN 128D AKTİVASYONLARI ÇIKAR
# ============================================================

examples = []
all_vectors = []

for kind, rows in [("ID", id_rows), ("OOD", ood_rows)]:
    print(f"{kind} aktivasyonları çıkarılıyor...")

    for idx, r in enumerate(rows, start=1):
        tokens, mat128 = capture_prompt(model, r["input_text"])
        roles = find_role_positions(tokens)

        start = len(all_vectors)
        all_vectors.extend(mat128)

        examples.append({
            "kind": kind,
            "example_index": idx,
            "question": r["input_text"],
            "target": r["target_text"],
            "tokens": tokens,
            "roles": roles,
            "start": start,
            "count": len(mat128),
        })

        if idx % 20 == 0:
            print(f"  {idx}/{len(rows)}")

X = np.asarray(all_vectors, dtype=np.float64)

if X.ndim != 2 or X.shape[1] != 128:
    raise RuntimeError(f"[N,128] bekleniyordu, bulunan: {X.shape}")

# ============================================================
# 5) ORTAK PCA 128
# ============================================================

pca = PCA(n_components=128)
Z = pca.fit_transform(X)
explained = pca.explained_variance_ratio_ * 100.0

for ex in examples:
    s = ex["start"]
    e = s + ex["count"]
    ex["pc128"] = Z[s:e]

BLOCKS = [(i, i + 3) for i in range(0, 126, 3)]

# ============================================================
# 6) BLOK DÜZEYİ ANALİZ
# ============================================================

block_rows = []
per_example_rows = []
aggregate = {
    "ID": defaultdict(int),
    "OOD": defaultdict(int),
}

for ex in examples:
    kind = ex["kind"]
    roles = ex["roles"]
    pc = ex["pc128"]

    ex_counts = defaultdict(int)

    for block_no, (s, e) in enumerate(BLOCKS, start=1):
        block = pc[:, s:e]

        cos_a = cosine(
            block[roles["dividend_first_x"]],
            block[roles["divisor_x"]]
        )
        cos_b = cosine(
            block[roles["dividend_lead_digit"]],
            block[roles["divisor_const_digit"]]
        )

        a = state(cos_a, THRESHOLD)
        b = state(cos_b, THRESHOLD)
        code = f"{a}{b}"

        aggregate[kind][code] += 1
        ex_counts[code] += 1

        block_rows.append({
            "kind": kind,
            "example_index": ex["example_index"],
            "question": ex["question"],
            "block": block_no,
            "pc_start": s + 1,
            "pc_end": e,
            "cos_A": cos_a,
            "A_VAR": a,
            "cos_B": cos_b,
            "B_VAR": b,
            "state": code,
            "block_variance_percent": float(explained[s:e].sum()),
        })

    per_example_rows.append({
        "kind": kind,
        "example_index": ex["example_index"],
        "question": ex["question"],
        "11_count": ex_counts["11"],
        "10_count": ex_counts["10"],
        "01_count": ex_counts["01"],
        "00_count": ex_counts["00"],
        "11_percent": 100.0 * ex_counts["11"] / len(BLOCKS),
        "10_percent": 100.0 * ex_counts["10"] / len(BLOCKS),
        "01_percent": 100.0 * ex_counts["01"] / len(BLOCKS),
        "00_percent": 100.0 * ex_counts["00"] / len(BLOCKS),
    })

# ============================================================
# 7) CSV'LER
# ============================================================

block_csv = OUT / "block_level.csv"
with block_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=block_rows[0].keys())
    w.writeheader()
    w.writerows(block_rows)

per_ex_csv = OUT / "per_example_summary.csv"
with per_ex_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=per_example_rows[0].keys())
    w.writeheader()
    w.writerows(per_example_rows)

agg_rows = []
for kind in ["ID", "OOD"]:
    total = sum(aggregate[kind][s] for s in ["11", "10", "01", "00"])
    for code in ["11", "10", "01", "00"]:
        c = aggregate[kind][code]
        agg_rows.append({
            "kind": kind,
            "state": code,
            "count": c,
            "total": total,
            "percent": 100.0 * c / total if total else np.nan,
        })

agg_csv = OUT / "aggregate_summary.csv"
with agg_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=agg_rows[0].keys())
    w.writeheader()
    w.writerows(agg_rows)

# ============================================================
# 8) EŞİK DUYARLILIĞI 0.70 / 0.80 / 0.90
# ============================================================

sens_rows = []

for threshold in SENSITIVITY:
    counts_by_kind = {
        "ID": defaultdict(int),
        "OOD": defaultdict(int),
    }

    for ex in examples:
        kind = ex["kind"]
        roles = ex["roles"]
        pc = ex["pc128"]

        for s, e in BLOCKS:
            block = pc[:, s:e]

            ca = cosine(
                block[roles["dividend_first_x"]],
                block[roles["divisor_x"]]
            )
            cb = cosine(
                block[roles["dividend_lead_digit"]],
                block[roles["divisor_const_digit"]]
            )

            code = f"{state(ca, threshold)}{state(cb, threshold)}"
            counts_by_kind[kind][code] += 1

    for kind in ["ID", "OOD"]:
        total = sum(counts_by_kind[kind][s] for s in ["11", "10", "01", "00"])
        for code in ["11", "10", "01", "00"]:
            c = counts_by_kind[kind][code]
            sens_rows.append({
                "threshold": threshold,
                "kind": kind,
                "state": code,
                "count": c,
                "percent": 100.0 * c / total if total else np.nan,
            })

sens_csv = OUT / "threshold_sensitivity.csv"
with sens_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=sens_rows[0].keys())
    w.writeheader()
    w.writerows(sens_rows)

# ============================================================
# 9) GRAFİK
# ============================================================

states = ["11", "10", "01", "00"]

def pct(kind, state_name):
    total = sum(aggregate[kind][s] for s in states)
    return 100.0 * aggregate[kind][state_name] / total

id_pct = [pct("ID", s) for s in states]
ood_pct = [pct("OOD", s) for s in states]

x = np.arange(len(states))
w = 0.36

plt.figure(figsize=(9, 6))
plt.bar(x - w/2, id_pct, width=w, label="ID")
plt.bar(x + w/2, ood_pct, width=w, label="OOD")
plt.xticks(x, states)
plt.ylabel("Toplam 3D alt-uzayların yüzdesi")
plt.xlabel("Boolean durum")
plt.title(
    f"100 ID + 100 OOD | Rol-eşlenmiş Boolean alt-uzay\n"
    f"cos >= {THRESHOLD:.2f} = VAR"
)
plt.legend()
plt.tight_layout()
plot_path = OUT / "boolean_100x100_ID_vs_OOD.png"
plt.savefig(plot_path, dpi=190)
plt.close()

# ============================================================
# 10) MANIFEST
# ============================================================

manifest = {
    "n_id": N_ID,
    "n_ood": N_OOD,
    "seed": SEED,
    "checkpoint": "best.pt",
    "stage": "L1 Residual",
    "real_dimension": 128,
    "pca_components": 128,
    "three_dimensional_blocks": len(BLOCKS),
    "threshold": THRESHOLD,
    "A": "dividend_first_x <-> divisor_x",
    "B": "dividend_lead_digit <-> divisor_const_digit",
    "aggregate": {
        kind: {s: int(aggregate[kind][s]) for s in states}
        for kind in ["ID", "OOD"]
    },
    "files": {
        "aggregate_summary": str(agg_csv),
        "per_example_summary": str(per_ex_csv),
        "block_level": str(block_csv),
        "threshold_sensitivity": str(sens_csv),
        "plot": str(plot_path),
    }
}

with (OUT / "manifest.json").open("w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

# ============================================================
# 11) EKRAN ÇIKTISI
# ============================================================

print("\n" + "=" * 78)
print("100x100 BOOLEAN ANALİZİ TAMAMLANDI")
print("=" * 78)

for kind in ["ID", "OOD"]:
    total = sum(aggregate[kind][s] for s in states)
    print(kind)
    for code in states:
        c = aggregate[kind][code]
        p = 100.0 * c / total
        print(f"  {code}: {c:4d} / {total}  ({p:6.2f}%)")
    print()

print("Çıktı klasörü:", OUT)
print("Üretilen dosyalar:")
for p in sorted(OUT.iterdir()):
    if p.is_file():
        print(" ", p.name)
