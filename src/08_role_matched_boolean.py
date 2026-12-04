# -*- coding: utf-8 -*-
"""
PolyDiv Polynomial Division
08_role_matched_boolean.py

Amaç
-----
07_boolean_altuzay.py içindeki "aynı token türünün bütün occurrence çiftlerinden
maksimum cosine alma" yanlılığını kaldırır.

Bu sürümde A ve B, tek tek MATEMATİKSEL ROL pozisyonlarıyla tanımlanır.

A = dividend içindeki ilk x  <-> divisor içindeki x
B = dividend baş katsayısının ilk rakam tokenı <-> divisor sabitinin rakam tokenı

Böylece ID uzun/kısa, OOD daha uzun olsa bile:
- her ilişkide yalnızca TEK eşleşme vardır
- fazla x, ^, * bulunması "daha çok piyango bileti" avantajı sağlamaz

Her 3D PCA alt-uzayında:
  cosine >= eşik  -> VAR = 1
  cosine <  eşik  -> YOK = 0

Sonra A/B için:
  11, 10, 01, 00
ID ve OOD ayrı ayrı sayılır.

Ayrıca 0.70 / 0.80 / 0.90 eşik duyarlılığı raporlanır.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
RONTGEN = ROOT / "rontgen"
OUT = ROOT / "role_matched_boolean"
OUT.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = ["step0000", "step1000", "step2000", "step3000", "step4000", "best"]

STAGES = [
    (0, "attn_out",   "L0 Attention"),
    (0, "mlp_out",    "L0 MLP"),
    (0, "resid_post", "L0 Residual"),
    (1, "attn_out",   "L1 Attention"),
    (1, "mlp_out",    "L1 MLP"),
    (1, "resid_post", "L1 Residual"),
]

TARGET_CHECKPOINT = "best"
TARGET_LAYER = 1
TARGET_KEY = "resid_post"
THRESHOLD = 0.80
SENSITIVITY = [0.70, 0.80, 0.90]

def load_capture(cp, kind):
    p = RONTGEN / f"{cp}_{kind}.pt"
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)

def as_matrix(x):
    a = x.detach().cpu().float().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"2D aktivasyon bekleniyordu: {a.shape}")
    return np.asarray(a, dtype=np.float64)

def cosine(a, b, eps=1e-12):
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den < eps:
        return np.nan
    return float(np.dot(a, b) / den)

def find_comma(tokens):
    for i, t in enumerate(tokens):
        if t == ",":
            return i
    raise ValueError("Virgül tokenı bulunamadı.")

def find_role_positions(tokens):
    """
    Soru token yapısına göre dört tekil rol çıkarır.

    DIV ( dividend , divisor )

    A:
      dividend_first_x
      divisor_x

    B:
      dividend_lead_digit
      divisor_const_digit
    """
    comma = find_comma(tokens)

    # "DIV", "(" sonrasında dividend başlıyor.
    left_start = 2 if len(tokens) > 2 else 0
    left = list(range(left_start, comma))
    right = list(range(comma + 1, len(tokens)))

    dividend_x = next((i for i in left if tokens[i] == "x"), None)
    divisor_x = next((i for i in right if tokens[i] == "x"), None)

    # İlk x'ten önceki ilk rakamı baş katsayı rakamı kabul et.
    if dividend_x is None:
        raise ValueError("Dividend x bulunamadı.")
    dividend_lead_digit = next(
        (i for i in left if i < dividend_x and str(tokens[i]).isdigit()),
        None
    )

    # Divisor x'ten sonraki ilk rakam sabit terimin rakamıdır.
    if divisor_x is None:
        raise ValueError("Divisor x bulunamadı.")
    divisor_const_digit = next(
        (i for i in right if i > divisor_x and str(tokens[i]).isdigit()),
        None
    )

    roles = {
        "dividend_first_x": dividend_x,
        "divisor_x": divisor_x,
        "dividend_lead_digit": dividend_lead_digit,
        "divisor_const_digit": divisor_const_digit,
    }

    if any(v is None for v in roles.values()):
        raise ValueError(f"Rol pozisyonlarından biri bulunamadı: {roles}\nTokens={tokens}")

    return roles

def state(score, threshold):
    return 1 if score >= threshold else 0

# ============================================================
# 1) ORTAK 128-PC PCA
# ============================================================

all_vectors = []

for cp in CHECKPOINTS:
    for kind in ["ID", "OOD"]:
        cap = load_capture(cp, kind)
        if cap is None:
            continue
        for li, key, _ in STAGES:
            if li >= len(cap["layers"]):
                continue
            layer = cap["layers"][li]
            if key not in layer:
                continue
            all_vectors.extend(as_matrix(layer[key]))

X = np.asarray(all_vectors, dtype=np.float64)

if X.ndim != 2 or X.shape[1] != 128:
    raise RuntimeError(f"[N,128] bekleniyordu, bulunan {X.shape}")

pca = PCA(n_components=128)
pca.fit(X)
explained = pca.explained_variance_ratio_ * 100.0

BLOCKS = [(i, i + 3) for i in range(0, 126, 3)]

# ============================================================
# 2) HEDEF ID/OOD
# ============================================================

data = {}

for kind in ["ID", "OOD"]:
    cap = load_capture(TARGET_CHECKPOINT, kind)
    if cap is None:
        raise FileNotFoundError(f"{TARGET_CHECKPOINT}_{kind}.pt bulunamadı.")

    tokens = list(cap["tokens"])
    mat = as_matrix(cap["layers"][TARGET_LAYER][TARGET_KEY])

    n = min(len(tokens), len(mat))
    tokens = tokens[:n]
    mat = mat[:n]

    roles = find_role_positions(tokens)
    pc = pca.transform(mat)

    data[kind] = {
        "cap": cap,
        "tokens": tokens,
        "roles": roles,
        "pc": pc,
    }

# ============================================================
# 3) BLOK ANALİZİ
# ============================================================

rows = []
counts = {"ID": defaultdict(int), "OOD": defaultdict(int)}

for kind in ["ID", "OOD"]:
    tokens = data[kind]["tokens"]
    roles = data[kind]["roles"]
    pc = data[kind]["pc"]

    ia1 = roles["dividend_first_x"]
    ia2 = roles["divisor_x"]
    ib1 = roles["dividend_lead_digit"]
    ib2 = roles["divisor_const_digit"]

    for block_no, (s, e) in enumerate(BLOCKS, start=1):
        block = pc[:, s:e]

        cos_a = cosine(block[ia1], block[ia2])
        cos_b = cosine(block[ib1], block[ib2])

        a = state(cos_a, THRESHOLD)
        b = state(cos_b, THRESHOLD)
        code = f"{a}{b}"
        counts[kind][code] += 1

        rows.append({
            "kind": kind,
            "block": block_no,
            "pc_start": s + 1,
            "pc_end": e,
            "A_role_1": "dividend_first_x",
            "A_token_1": tokens[ia1],
            "A_pos_1": ia1,
            "A_role_2": "divisor_x",
            "A_token_2": tokens[ia2],
            "A_pos_2": ia2,
            "cos_A": cos_a,
            "A_VAR": a,
            "B_role_1": "dividend_lead_digit",
            "B_token_1": tokens[ib1],
            "B_pos_1": ib1,
            "B_role_2": "divisor_const_digit",
            "B_token_2": tokens[ib2],
            "B_pos_2": ib2,
            "cos_B": cos_b,
            "B_VAR": b,
            "boolean_state": code,
            "block_variance_percent": float(explained[s:e].sum()),
        })

blocks_csv = OUT / "role_matched_blocks.csv"
with blocks_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

# ============================================================
# 4) ÖZET
# ============================================================

summary_rows = []
for kind in ["ID", "OOD"]:
    total = sum(counts[kind][s] for s in ["11", "10", "01", "00"])
    for code in ["11", "10", "01", "00"]:
        c = counts[kind][code]
        summary_rows.append({
            "kind": kind,
            "state": code,
            "count": c,
            "total": total,
            "percent": 100.0 * c / total if total else np.nan,
        })

summary_csv = OUT / "role_matched_summary.csv"
with summary_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    w.writeheader()
    w.writerows(summary_rows)

# ============================================================
# 5) EŞİK DUYARLILIĞI
# ============================================================

sens_rows = []

for threshold in SENSITIVITY:
    for kind in ["ID", "OOD"]:
        tokens = data[kind]["tokens"]
        roles = data[kind]["roles"]
        pc = data[kind]["pc"]

        cts = defaultdict(int)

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
            cts[code] += 1

        total = sum(cts[x] for x in ["11", "10", "01", "00"])

        for code in ["11", "10", "01", "00"]:
            sens_rows.append({
                "threshold": threshold,
                "kind": kind,
                "state": code,
                "count": cts[code],
                "percent": 100.0 * cts[code] / total if total else np.nan,
            })

sens_csv = OUT / "role_matched_threshold_sensitivity.csv"
with sens_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=sens_rows[0].keys())
    w.writeheader()
    w.writerows(sens_rows)

# ============================================================
# 6) GRAFİK
# ============================================================

states = ["11", "10", "01", "00"]
id_counts = [counts["ID"][s] for s in states]
ood_counts = [counts["OOD"][s] for s in states]

x = np.arange(len(states))
width = 0.36

plt.figure(figsize=(9, 6))
plt.bar(x - width/2, id_counts, width=width, label="ID")
plt.bar(x + width/2, ood_counts, width=width, label="OOD")
plt.xticks(x, states)
plt.xlabel("Boolean durum")
plt.ylabel("3D PCA alt-uzay sayısı")
plt.title(
    "Rol-eşlenmiş Boolean analizi\n"
    f"A: dividend ilk x ↔ divisor x | "
    f"B: baş katsayı rakamı ↔ divisor sabit rakamı | "
    f"cos ≥ {THRESHOLD:.2f} = VAR"
)
plt.legend()
plt.tight_layout()
plot_path = OUT / "role_matched_ID_vs_OOD.png"
plt.savefig(plot_path, dpi=190)
plt.close()

# ============================================================
# 7) MANIFEST
# ============================================================

manifest = {
    "method": "role-matched Boolean subspace analysis",
    "checkpoint": TARGET_CHECKPOINT,
    "stage": "L1 Residual",
    "real_dimension": 128,
    "pca_components": 128,
    "three_dimensional_blocks": 42,
    "pcs_used": "PC1-PC126",
    "pcs_unused": "PC127-PC128",
    "threshold": THRESHOLD,
    "relation_A": {
        "role_1": "dividend_first_x",
        "role_2": "divisor_x",
    },
    "relation_B": {
        "role_1": "dividend_lead_digit",
        "role_2": "divisor_const_digit",
    },
    "counts": {
        k: {s: int(counts[k][s]) for s in ["11", "10", "01", "00"]}
        for k in ["ID", "OOD"]
    },
    "role_positions": {
        k: data[k]["roles"]
        for k in ["ID", "OOD"]
    },
    "files": {
        "blocks": str(blocks_csv),
        "summary": str(summary_csv),
        "sensitivity": str(sens_csv),
        "plot": str(plot_path),
    }
}

with (OUT / "role_matched_manifest.json").open("w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

# ============================================================
# 8) EKRAN
# ============================================================

print("=" * 78)
print("08 ROL-EŞLENMİŞ BOOLEAN ALT-UZAY")
print("=" * 78)
print("A = dividend ilk x  <-> divisor x")
print("B = dividend baş katsayı rakamı <-> divisor sabit rakamı")
print(f"VAR = cosine >= {THRESHOLD}")
print("Her ilişki için yalnız TEK pozisyon çifti kullanılıyor.")
print()

for kind in ["ID", "OOD"]:
    print(kind)
    print("  roller:", data[kind]["roles"])
    for code in ["11", "10", "01", "00"]:
        print(f"  {code}: {counts[kind][code]:2d} blok")
    print()

print("Üretilen dosyalar:")
for p in sorted(OUT.iterdir()):
    if p.is_file():
        print(" ", p.name)
