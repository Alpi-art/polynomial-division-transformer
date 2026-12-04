# -*- coding: utf-8 -*-
"""
PolyDiv Polynomial Division
07_boolean_altuzay.py

Amaç
-----
128D iç temsili PCA eksenlerinde 3'erli alt-uzaylara ayırır:

  PC1-3, PC4-6, ..., PC124-126

Toplam 42 adet 3D alt-uzay kullanılır.
PC127-128 iki boyut kaldığı için ana Boolean sayımına dahil edilmez.

Her 3D blokta iki token ilişkisi için cosine similarity hesaplanır:

  cosine >= THRESHOLD  -> VAR = 1
  cosine <  THRESHOLD  -> YOK = 0

Sonra A ve B ilişkileri için dört Boolean durum sayılır:

  11 = A VAR, B VAR
  10 = A VAR, B YOK
  01 = A YOK, B VAR
  00 = A YOK, B YOK

ID ve OOD ayrı ayrı raporlanır.

Ek olarak:
- bütün token çiftlerinin 42 bloktaki "VAR" kararlılık oranını çıkarır.
- 0.70 / 0.80 / 0.90 eşik duyarlılığı üretir.

Önemli metodolojik not
----------------------
PCA, bütün checkpoint + stage + ID/OOD 128D aktivasyonlarına ortak olarak fit edilir.
Böylece tüm 3D bloklar aynı ortogonal PCA koordinat sisteminden gelir.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# ============================================================
# 0) AYARLAR
# ============================================================

ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
RONTGEN = ROOT / "rontgen"
OUT = ROOT / "boolean_altuzay"
OUT.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = ["step0000", "step1000", "step2000", "step3000", "step4000", "best"]

# Ortak PCA'yı fit ederken bu stage'lerin hepsini kullanıyoruz.
STAGES = [
    (0, "attn_out",   "L0 Attention"),
    (0, "mlp_out",    "L0 MLP"),
    (0, "resid_post", "L0 Residual"),
    (1, "attn_out",   "L1 Attention"),
    (1, "mlp_out",    "L1 MLP"),
    (1, "resid_post", "L1 Residual"),
]

# Boolean analizi için ana hedef durum:
TARGET_CHECKPOINT = "best"
TARGET_LAYER = 1
TARGET_KEY = "resid_post"
TARGET_STAGE_NAME = "L1 Residual"

# "Dar açı = VAR" kuralı
THRESHOLD = 0.80

# İlk deney için iki ilişki.
# İstersen yalnız bu dört tokenı değiştir.
RELATION_A = ("x", "^")
RELATION_B = ("x", "*")

SENSITIVITY_THRESHOLDS = [0.70, 0.80, 0.90]

# ============================================================
# 1) YARDIMCI FONKSİYONLAR
# ============================================================

def load_capture(checkpoint: str, kind: str):
    p = RONTGEN / f"{checkpoint}_{kind}.pt"
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)

def as_matrix(x):
    if isinstance(x, torch.Tensor):
        a = x.detach().cpu().float().numpy()
    else:
        a = np.asarray(x, dtype=np.float32)

    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]

    if a.ndim != 2:
        return None

    return np.asarray(a, dtype=np.float64)

def cosine(a, b, eps=1e-12):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den < eps:
        return np.nan
    return float(np.dot(a, b) / den)

def token_positions(tokens, token):
    return [i for i, t in enumerate(tokens) if t == token]

def relation_score(coords3, tokens, token_a, token_b):
    """
    Aynı token birden fazla kez geçebileceği için,
    bütün occurrence çiftlerinin cosine'larını hesaplar ve
    en yüksek cosine'ı ilişki skoru kabul eder.

    Böylece soru şu olur:
    "Bu 3D alt-uzayda bu iki token türünün en az bir güçlü eşleşmesi var mı?"
    """
    ia = token_positions(tokens, token_a)
    ib = token_positions(tokens, token_b)

    if not ia or not ib:
        return np.nan

    vals = []
    for i in ia:
        for j in ib:
            if i == j:
                continue
            c = cosine(coords3[i], coords3[j])
            if not np.isnan(c):
                vals.append(c)

    if not vals:
        return np.nan

    return float(max(vals))

def state_from_score(score, threshold):
    if np.isnan(score):
        return None
    return 1 if score >= threshold else 0

def bool_code(a, b):
    if a is None or b is None:
        return "NA"
    return f"{a}{b}"

# ============================================================
# 2) BÜTÜN 128D VEKTÖRLERİ TOPLA — ORTAK PCA
# ============================================================

all_vectors = []

for cp in CHECKPOINTS:
    for kind in ["ID", "OOD"]:
        cap = load_capture(cp, kind)
        if cap is None:
            continue

        for layer_idx, key, _stage_name in STAGES:
            if layer_idx >= len(cap["layers"]):
                continue

            layer = cap["layers"][layer_idx]
            if key not in layer:
                continue

            mat = as_matrix(layer[key])
            if mat is None:
                continue

            all_vectors.extend(mat)

X = np.asarray(all_vectors, dtype=np.float64)

if X.ndim != 2 or X.shape[1] != 128:
    raise RuntimeError(f"Ortak PCA için [N,128] bekleniyordu, bulunan: {X.shape}")

if X.shape[0] < 128:
    raise RuntimeError(
        f"128 PCA bileşeni için en az 128 örnek gerekir. Bulunan örnek: {X.shape[0]}"
    )

pca = PCA(n_components=128)
pca.fit(X)

explained = pca.explained_variance_ratio_ * 100.0

# 42 x 3 = 126 PC. Son 2 PC ana blok analizine alınmıyor.
BLOCKS = [(i, i + 3) for i in range(0, 126, 3)]

# ============================================================
# 3) HEDEF ID / OOD TEMSİLLERİNİ 128 PCA KOORDİNATINA TAŞI
# ============================================================

target_data = {}

for kind in ["ID", "OOD"]:
    cap = load_capture(TARGET_CHECKPOINT, kind)
    if cap is None:
        raise FileNotFoundError(f"{TARGET_CHECKPOINT}_{kind}.pt bulunamadı.")

    layer = cap["layers"][TARGET_LAYER]

    if TARGET_KEY not in layer:
        raise KeyError(f"{kind}: {TARGET_KEY} cache içinde bulunamadı.")

    mat128 = as_matrix(layer[TARGET_KEY])
    tokens = list(cap.get("tokens", []))

    n = min(len(mat128), len(tokens))
    mat128 = mat128[:n]
    tokens = tokens[:n]

    pc128 = pca.transform(mat128)

    target_data[kind] = {
        "capture": cap,
        "tokens": tokens,
        "pc128": pc128,
    }

# ============================================================
# 4) A/B BOOLEAN BLOK ANALİZİ
# ============================================================

block_rows = []
summary_counts = {
    "ID": defaultdict(int),
    "OOD": defaultdict(int),
}

for kind in ["ID", "OOD"]:
    tokens = target_data[kind]["tokens"]
    pc128 = target_data[kind]["pc128"]

    for block_idx, (start, end) in enumerate(BLOCKS, start=1):
        coords3 = pc128[:, start:end]

        score_a = relation_score(coords3, tokens, *RELATION_A)
        score_b = relation_score(coords3, tokens, *RELATION_B)

        a = state_from_score(score_a, THRESHOLD)
        b = state_from_score(score_b, THRESHOLD)
        code = bool_code(a, b)

        summary_counts[kind][code] += 1

        block_rows.append({
            "kind": kind,
            "block": block_idx,
            "pc_start": start + 1,
            "pc_end": end,
            "relation_A": f"{RELATION_A[0]}<->{RELATION_A[1]}",
            "cos_A": score_a,
            "A_VAR": "" if a is None else a,
            "relation_B": f"{RELATION_B[0]}<->{RELATION_B[1]}",
            "cos_B": score_b,
            "B_VAR": "" if b is None else b,
            "boolean_state": code,
            "block_variance_percent": float(explained[start:end].sum()),
        })

blocks_csv = OUT / "boolean_blocks.csv"
with blocks_csv.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=block_rows[0].keys())
    writer.writeheader()
    writer.writerows(block_rows)

# ============================================================
# 5) ÖZET 11 / 10 / 01 / 00
# ============================================================

summary_rows = []
for kind in ["ID", "OOD"]:
    total = sum(summary_counts[kind][s] for s in ["11", "10", "01", "00"])

    for state in ["11", "10", "01", "00"]:
        count = summary_counts[kind][state]
        pct = 100.0 * count / total if total else np.nan

        summary_rows.append({
            "kind": kind,
            "state": state,
            "count": count,
            "total_valid_blocks": total,
            "percent": pct,
        })

summary_csv = OUT / "boolean_summary.csv"
with summary_csv.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    writer.writeheader()
    writer.writerows(summary_rows)

# ============================================================
# 6) BÜTÜN TOKEN ÇİFTLERİ İÇİN KARARLILIK
# ============================================================

pair_rows = []

for kind in ["ID", "OOD"]:
    tokens = target_data[kind]["tokens"]
    pc128 = target_data[kind]["pc128"]

    unique_tokens = sorted(set(tokens))

    for ta, tb in combinations(unique_tokens, 2):
        valid = 0
        present = 0
        scores = []

        for start, end in BLOCKS:
            coords3 = pc128[:, start:end]
            score = relation_score(coords3, tokens, ta, tb)

            if np.isnan(score):
                continue

            valid += 1
            scores.append(score)

            if score >= THRESHOLD:
                present += 1

        if valid == 0:
            continue

        pair_rows.append({
            "kind": kind,
            "token_A": ta,
            "token_B": tb,
            "threshold": THRESHOLD,
            "VAR_blocks": present,
            "valid_blocks": valid,
            "stability_percent": 100.0 * present / valid,
            "mean_cosine": float(np.mean(scores)),
            "max_cosine": float(np.max(scores)),
            "min_cosine": float(np.min(scores)),
        })

pair_rows.sort(
    key=lambda r: (r["kind"], -r["stability_percent"], -r["mean_cosine"])
)

pairs_csv = OUT / "pair_stability.csv"
with pairs_csv.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=pair_rows[0].keys())
    writer.writeheader()
    writer.writerows(pair_rows)

# ============================================================
# 7) EŞİK DUYARLILIĞI
# ============================================================

sens_rows = []

for threshold in SENSITIVITY_THRESHOLDS:
    for kind in ["ID", "OOD"]:
        tokens = target_data[kind]["tokens"]
        pc128 = target_data[kind]["pc128"]

        counts = defaultdict(int)

        for start, end in BLOCKS:
            coords3 = pc128[:, start:end]

            sa = relation_score(coords3, tokens, *RELATION_A)
            sb = relation_score(coords3, tokens, *RELATION_B)

            a = state_from_score(sa, threshold)
            b = state_from_score(sb, threshold)
            counts[bool_code(a, b)] += 1

        total = sum(counts[s] for s in ["11", "10", "01", "00"])

        for state in ["11", "10", "01", "00"]:
            count = counts[state]
            sens_rows.append({
                "threshold": threshold,
                "kind": kind,
                "state": state,
                "count": count,
                "percent": 100.0 * count / total if total else np.nan,
            })

sens_csv = OUT / "threshold_sensitivity.csv"
with sens_csv.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=sens_rows[0].keys())
    writer.writeheader()
    writer.writerows(sens_rows)

# ============================================================
# 8) BAR GRAFİĞİ
# ============================================================

states = ["11", "10", "01", "00"]

id_counts = [summary_counts["ID"][s] for s in states]
ood_counts = [summary_counts["OOD"][s] for s in states]

x = np.arange(len(states))
w = 0.36

plt.figure(figsize=(9, 6))
plt.bar(x - w/2, id_counts, width=w, label="ID")
plt.bar(x + w/2, ood_counts, width=w, label="OOD")
plt.xticks(x, states)
plt.xlabel("Boolean durum")
plt.ylabel("3D alt-uzay sayısı")
plt.title(
    f"A={RELATION_A[0]}↔{RELATION_A[1]}  |  "
    f"B={RELATION_B[0]}↔{RELATION_B[1]}  |  "
    f"cos ≥ {THRESHOLD:.2f} = VAR"
)
plt.legend()
plt.tight_layout()

plot_path = OUT / "boolean_states_ID_vs_OOD.png"
plt.savefig(plot_path, dpi=190)
plt.close()

# ============================================================
# 9) JSON ÖZET
# ============================================================

json_summary = {
    "target_checkpoint": TARGET_CHECKPOINT,
    "target_stage": TARGET_STAGE_NAME,
    "real_dimension": 128,
    "pca_dimension": 128,
    "boolean_block_dimension": 3,
    "boolean_block_count": len(BLOCKS),
    "unused_last_pcs": [127, 128],
    "threshold": THRESHOLD,
    "VAR_definition": f"cosine similarity >= {THRESHOLD}",
    "YOK_definition": f"cosine similarity < {THRESHOLD}",
    "relation_A": list(RELATION_A),
    "relation_B": list(RELATION_B),
    "boolean_meaning": {
        "11": "A VAR, B VAR",
        "10": "A VAR, B YOK",
        "01": "A YOK, B VAR",
        "00": "A YOK, B YOK",
    },
    "counts": {
        kind: {s: int(summary_counts[kind][s]) for s in ["11", "10", "01", "00"]}
        for kind in ["ID", "OOD"]
    },
    "files": {
        "blocks_csv": str(blocks_csv),
        "summary_csv": str(summary_csv),
        "pair_stability_csv": str(pairs_csv),
        "threshold_sensitivity_csv": str(sens_csv),
        "plot": str(plot_path),
    }
}

with (OUT / "boolean_manifest.json").open("w", encoding="utf-8") as f:
    json.dump(json_summary, f, ensure_ascii=False, indent=2)

# ============================================================
# 10) EKRAN ÇIKTISI
# ============================================================

print("=" * 78)
print("BOOLEAN 3D ALT-UZAY ANALİZİ")
print("=" * 78)
print(f"Gerçek temsil           : 128D")
print(f"PCA                     : 128 bileşen")
print(f"3D alt-uzay sayısı      : {len(BLOCKS)}")
print(f"Kullanılan PC'ler       : PC1-PC126")
print(f"Dışarıda kalan          : PC127-PC128")
print(f"VAR kuralı              : cosine >= {THRESHOLD}")
print(f"A ilişkisi              : {RELATION_A[0]} <-> {RELATION_A[1]}")
print(f"B ilişkisi              : {RELATION_B[0]} <-> {RELATION_B[1]}")
print()

for kind in ["ID", "OOD"]:
    print(kind)
    for state in ["11", "10", "01", "00"]:
        print(f"  {state}: {summary_counts[kind][state]:2d} blok")
    print()

print("Üretilen dosyalar:")
for p in sorted(OUT.iterdir()):
    if p.is_file():
        print(" ", p.name)
