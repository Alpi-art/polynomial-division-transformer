# -*- coding: utf-8 -*-
"""
PolyDiv Polynomial Division
05_analiz.py

04_rontgen.py tarafından oluşturulan .pt dosyalarını analiz eder.

Üretilenler:
1) layer_metrics.csv
2) id_ood_cosine.csv
3) residual_norm_by_checkpoint.png
4) attention_entropy_by_checkpoint.png
5) id_ood_cosine_by_checkpoint.png
6) best_layer0_pca3d.png
7) best_layer1_pca3d.png
8) analysis_summary.json

Not:
- Modelin gerçek iç uzayı 128 boyuttur.
- PCA grafikleri 128D -> 3D görselleştirme projeksiyonudur.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

try:
    from sklearn.decomposition import PCA
except ImportError:
    raise SystemExit("scikit-learn eksik. Colab'da: !pip install scikit-learn")

# ============================================================
# 0) YOLLAR
# ============================================================

ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
RONTGEN_DIR = ROOT / "rontgen"
OUT_DIR = ROOT / "analiz"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_ORDER = [
    "step0000",
    "step1000",
    "step2000",
    "step3000",
    "step4000",
    "best",
]

KINDS = ["ID", "OOD"]

# ============================================================
# 1) YARDIMCI FONKSİYONLAR
# ============================================================

def to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)

def squeeze_batch(x):
    a = to_np(x)
    if a.ndim >= 1 and a.shape[0] == 1:
        a = a[0]
    return a

def vector_norm_mean(x):
    """
    Son eksen embedding/hidden boyutu kabul edilir.
    Örn [T,128] -> her token normu -> ortalama.
    """
    a = squeeze_batch(x)
    if a.ndim == 1:
        return float(np.linalg.norm(a))
    norms = np.linalg.norm(a, axis=-1)
    return float(np.mean(norms))

def mean_hidden_vector(x):
    """
    [T,D] -> [D] mean-pool.
    """
    a = squeeze_batch(x)
    if a.ndim == 1:
        return a.astype(np.float64)
    return np.mean(a, axis=0).astype(np.float64)

def cosine(a, b, eps=1e-12):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den < eps:
        return float("nan")
    return float(np.dot(a, b) / den)

def attention_entropy(weights):
    """
    Beklenen tipik shape:
      [1,H,T,T] veya [H,T,T]

    Her head ve query pozisyonu için entropy hesaplar,
    sonra ortalamasını alır.
    Normalize eder: 0 = çok keskin, 1 = yaklaşık uniform.
    """
    a = squeeze_batch(weights)

    if a.ndim == 2:
        a = a[None, :, :]      # [1,T,T]

    if a.ndim != 3:
        return float("nan")

    # Sayısal güvenlik: negatifleri temizle ve son eksende normalize et.
    a = np.clip(a, 0.0, None)
    denom = a.sum(axis=-1, keepdims=True)
    denom = np.where(denom <= 0, 1.0, denom)
    p = a / denom

    eps = 1e-12
    ent = -(p * np.log(p + eps)).sum(axis=-1)  # [H,T]

    T = p.shape[-1]
    if T > 1:
        ent = ent / math.log(T)

    return float(np.mean(ent))

def load_capture(checkpoint, kind):
    p = RONTGEN_DIR / f"{checkpoint}_{kind}.pt"
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)

def available_checkpoint_names():
    names = []
    for c in CHECKPOINT_ORDER:
        if (RONTGEN_DIR / f"{c}_ID.pt").exists() and (RONTGEN_DIR / f"{c}_OOD.pt").exists():
            names.append(c)
    return names

# ============================================================
# 2) DOSYALARI KONTROL ET
# ============================================================

checkpoints = available_checkpoint_names()

if not checkpoints:
    raise FileNotFoundError(
        f"Röntgen dosyaları bulunamadı: {RONTGEN_DIR}\n"
        "Önce 04_rontgen.py çalışmış olmalı."
    )

print("=" * 78)
print("05 ANALİZ")
print("=" * 78)
print("Röntgen klasörü:", RONTGEN_DIR)
print("Çıktı klasörü  :", OUT_DIR)
print("Checkpointler  :", ", ".join(checkpoints))

# ============================================================
# 3) LAYER METRİKLERİ
# ============================================================

metric_rows = []

for checkpoint in checkpoints:
    for kind in KINDS:
        cap = load_capture(checkpoint, kind)
        if cap is None:
            continue

        for layer in cap["layers"]:
            li = int(layer["layer"])

            row = {
                "checkpoint": checkpoint,
                "kind": kind,
                "layer": li,
                "correct": int(bool(cap.get("correct", False))),
                "question": cap.get("question", ""),
                "target": cap.get("target", ""),
                "prediction": cap.get("prediction", ""),
                "resid_norm_mean": "",
                "mlp_norm_mean": "",
                "attn_out_norm_mean": "",
                "attn_entropy": "",
            }

            if "resid_post" in layer:
                row["resid_norm_mean"] = vector_norm_mean(layer["resid_post"])

            if "mlp_out" in layer:
                row["mlp_norm_mean"] = vector_norm_mean(layer["mlp_out"])

            if "attn_out" in layer:
                row["attn_out_norm_mean"] = vector_norm_mean(layer["attn_out"])

            if "attn_weights" in layer:
                row["attn_entropy"] = attention_entropy(layer["attn_weights"])

            metric_rows.append(row)

metrics_csv = OUT_DIR / "layer_metrics.csv"
with metrics_csv.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=metric_rows[0].keys())
    writer.writeheader()
    writer.writerows(metric_rows)

# ============================================================
# 4) ID / OOD COSINE BENZERLİĞİ
# ============================================================

cos_rows = []

for checkpoint in checkpoints:
    id_cap = load_capture(checkpoint, "ID")
    ood_cap = load_capture(checkpoint, "OOD")

    n_layers = min(len(id_cap["layers"]), len(ood_cap["layers"]))

    for li in range(n_layers):
        id_layer = id_cap["layers"][li]
        ood_layer = ood_cap["layers"][li]

        row = {
            "checkpoint": checkpoint,
            "layer": li,
            "resid_cosine": "",
            "mlp_cosine": "",
            "attn_out_cosine": "",
        }

        if "resid_post" in id_layer and "resid_post" in ood_layer:
            row["resid_cosine"] = cosine(
                mean_hidden_vector(id_layer["resid_post"]),
                mean_hidden_vector(ood_layer["resid_post"]),
            )

        if "mlp_out" in id_layer and "mlp_out" in ood_layer:
            row["mlp_cosine"] = cosine(
                mean_hidden_vector(id_layer["mlp_out"]),
                mean_hidden_vector(ood_layer["mlp_out"]),
            )

        if "attn_out" in id_layer and "attn_out" in ood_layer:
            row["attn_out_cosine"] = cosine(
                mean_hidden_vector(id_layer["attn_out"]),
                mean_hidden_vector(ood_layer["attn_out"]),
            )

        cos_rows.append(row)

cos_csv = OUT_DIR / "id_ood_cosine.csv"
with cos_csv.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=cos_rows[0].keys())
    writer.writeheader()
    writer.writerows(cos_rows)

# ============================================================
# 5) GRAFİKLER
# ============================================================

def checkpoint_x():
    return np.arange(len(checkpoints))

def save_line_metric(metric_key, ylabel, filename):
    plt.figure(figsize=(10, 6))

    for kind in KINDS:
        for layer in sorted(set(r["layer"] for r in metric_rows)):
            rows = [
                r for r in metric_rows
                if r["kind"] == kind and r["layer"] == layer
            ]
            by_cp = {r["checkpoint"]: r for r in rows}
            ys = []

            for cp in checkpoints:
                r = by_cp.get(cp)
                if r is None or r[metric_key] == "":
                    ys.append(np.nan)
                else:
                    ys.append(float(r[metric_key]))

            plt.plot(
                checkpoint_x(),
                ys,
                marker="o",
                label=f"{kind} - Layer {layer}"
            )

    plt.xticks(checkpoint_x(), checkpoints, rotation=30)
    plt.xlabel("Checkpoint")
    plt.ylabel(ylabel)
    plt.title(ylabel + " — ID vs OOD")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / filename, dpi=180)
    plt.close()

save_line_metric(
    "resid_norm_mean",
    "Residual hidden-state ortalama normu",
    "residual_norm_by_checkpoint.png",
)

save_line_metric(
    "attn_entropy",
    "Attention entropy (0=keskin, 1=uniform)",
    "attention_entropy_by_checkpoint.png",
)

# Cosine grafik
plt.figure(figsize=(10, 6))

for layer in sorted(set(r["layer"] for r in cos_rows)):
    by_cp = {
        r["checkpoint"]: r
        for r in cos_rows
        if r["layer"] == layer
    }

    ys = []
    for cp in checkpoints:
        r = by_cp.get(cp)
        if r is None or r["resid_cosine"] == "":
            ys.append(np.nan)
        else:
            ys.append(float(r["resid_cosine"]))

    plt.plot(
        checkpoint_x(),
        ys,
        marker="o",
        label=f"Layer {layer}"
    )

plt.xticks(checkpoint_x(), checkpoints, rotation=30)
plt.xlabel("Checkpoint")
plt.ylabel("Cosine similarity")
plt.title("ID ve OOD mean residual temsil benzerliği")
plt.ylim(-1.05, 1.05)
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "id_ood_cosine_by_checkpoint.png", dpi=180)
plt.close()

# ============================================================
# 6) BEST CHECKPOINT 128D -> 3D PCA
# ============================================================

def token_matrix(layer, key="resid_post"):
    if key not in layer:
        return None
    a = squeeze_batch(layer[key])
    if a.ndim != 2:
        return None
    return a

def pca_best_layer(layer_index):
    id_cap = load_capture("best", "ID")
    ood_cap = load_capture("best", "OOD")

    if id_cap is None or ood_cap is None:
        return None

    id_mat = token_matrix(id_cap["layers"][layer_index], "resid_post")
    ood_mat = token_matrix(ood_cap["layers"][layer_index], "resid_post")

    if id_mat is None or ood_mat is None:
        return None

    X = np.vstack([id_mat, ood_mat])

    pca = PCA(n_components=3)
    Z = pca.fit_transform(X)

    n_id = len(id_mat)
    z_id = Z[:n_id]
    z_ood = Z[n_id:]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        z_id[:, 0], z_id[:, 1], z_id[:, 2],
        marker="o", label="ID tokenları"
    )

    ax.scatter(
        z_ood[:, 0], z_ood[:, 1], z_ood[:, 2],
        marker="^", label="OOD tokenları"
    )

    # Token etiketleri
    id_tokens = id_cap.get("tokens", [])
    ood_tokens = ood_cap.get("tokens", [])

    for i, token in enumerate(id_tokens):
        if i < len(z_id):
            ax.text(z_id[i, 0], z_id[i, 1], z_id[i, 2], str(token), fontsize=7)

    for i, token in enumerate(ood_tokens):
        if i < len(z_ood):
            ax.text(z_ood[i, 0], z_ood[i, 1], z_ood[i, 2], str(token), fontsize=7)

    evr = pca.explained_variance_ratio_ * 100

    ax.set_xlabel(f"PC1 ({evr[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({evr[1]:.1f}%)")
    ax.set_zlabel(f"PC3 ({evr[2]:.1f}%)")
    ax.set_title(
        f"BEST — Layer {layer_index} residual state\n"
        "Gerçek uzay: 128D | Görsel projeksiyon: PCA 3D"
    )
    ax.legend()

    out = OUT_DIR / f"best_layer{layer_index}_pca3d.png"
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close()

    return {
        "layer": layer_index,
        "explained_variance_ratio": evr.tolist(),
        "file": str(out),
    }

pca_results = []
for li in [0, 1]:
    r = pca_best_layer(li)
    if r:
        pca_results.append(r)

# ============================================================
# 7) ÖZET JSON
# ============================================================

summary = {
    "real_hidden_dimension": 128,
    "mlp_inner_dimension": 512,
    "attention_heads": 4,
    "head_dimension": 32,
    "visualization_dimension": 3,
    "pca_note": "PCA yalnız görselleştirme için 128D temsilleri 3D'ye indirger.",
    "checkpoints": checkpoints,
    "files": {
        "layer_metrics_csv": str(metrics_csv),
        "id_ood_cosine_csv": str(cos_csv),
        "residual_norm_plot": str(OUT_DIR / "residual_norm_by_checkpoint.png"),
        "attention_entropy_plot": str(OUT_DIR / "attention_entropy_by_checkpoint.png"),
        "id_ood_cosine_plot": str(OUT_DIR / "id_ood_cosine_by_checkpoint.png"),
    },
    "pca": pca_results,
}

with (OUT_DIR / "analysis_summary.json").open("w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

# ============================================================
# 8) EKRAN ÖZETİ
# ============================================================

print("\n" + "=" * 78)
print("ANALİZ TAMAMLANDI")
print("=" * 78)
print("Gerçek hidden-state boyutu : 128D")
print("MLP iç boyutu              : 512D")
print("Attention head sayısı      : 4")
print("Head başına boyut          : 32D")
print("PCA görselleştirme         : 3D")
print("\nÜretilen dosyalar:")

for p in sorted(OUT_DIR.iterdir()):
    if p.is_file():
        print(" ", p.name)
