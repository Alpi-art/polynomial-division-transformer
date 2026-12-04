# -*- coding: utf-8 -*-
"""
PolyDiv Polynomial Division
06_kup_gorsel.py

Amaç:
- 04_rontgen.py çıktılarındaki gerçek 128D aktivasyonları okur.
- TÜM checkpoint ve katman aşamalarını TEK bir ortak PCA uzayında 3D'ye indirger.
- Böylece noktaların zaman içindeki hareketleri karşılaştırılabilir olur.
- ID ve OOD tokenlarını aynı şeffaf 3D küpte gösteren interaktif HTML üretir.

Önemli:
Bu 3D küp modelin gerçek uzayı değildir.
Gerçek residual/attention/MLP temsilleri 128D'dir.
3D yalnız PCA projeksiyonudur.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

try:
    from sklearn.decomposition import PCA
except ImportError:
    raise SystemExit("scikit-learn eksik: !pip install scikit-learn")

try:
    import plotly.graph_objects as go
except ImportError:
    raise SystemExit("plotly eksik: !pip install plotly")

ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
RONTGEN = ROOT / "rontgen"
OUT = ROOT / "kup"
OUT.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = ["step0000", "step1000", "step2000", "step3000", "step4000", "best"]
KINDS = ["ID", "OOD"]

# Her layer için modelde gördüğümüz üç ana aşama.
STAGES = [
    (0, "attn_out",  "L0 Attention"),
    (0, "mlp_out",   "L0 MLP"),
    (0, "resid_post","L0 Residual"),
    (1, "attn_out",  "L1 Attention"),
    (1, "mlp_out",   "L1 MLP"),
    (1, "resid_post","L1 Residual"),
]

def load_capture(cp, kind):
    p = RONTGEN / f"{cp}_{kind}.pt"
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)

def arr128(x):
    a = x.detach().cpu().float().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        return None
    return a

captures = {}
for cp in CHECKPOINTS:
    for kind in KINDS:
        cap = load_capture(cp, kind)
        if cap is not None:
            captures[(cp, kind)] = cap

if not captures:
    raise FileNotFoundError(f"Röntgen dosyaları yok: {RONTGEN}")

# ---------------------------------------------------------------------
# 1) ORTAK PCA:
# Bütün checkpoint + ID/OOD + layer/stage vektörleri birlikte fit edilir.
# Böylece her frame aynı koordinat sisteminde kalır.
# ---------------------------------------------------------------------
all_vectors = []
records = []

for cp in CHECKPOINTS:
    for kind in KINDS:
        cap = captures.get((cp, kind))
        if cap is None:
            continue

        tokens = cap.get("tokens", [])

        for layer_idx, key, stage_name in STAGES:
            if layer_idx >= len(cap["layers"]):
                continue

            layer = cap["layers"][layer_idx]
            if key not in layer:
                continue

            mat = arr128(layer[key])
            if mat is None:
                continue

            n = min(len(mat), len(tokens))
            mat = mat[:n]

            start = len(all_vectors)
            all_vectors.extend(mat)

            records.append({
                "checkpoint": cp,
                "kind": kind,
                "layer": layer_idx,
                "key": key,
                "stage": stage_name,
                "tokens": list(tokens[:n]),
                "start": start,
                "count": n,
                "question": cap.get("question", ""),
                "target": cap.get("target", ""),
                "prediction": cap.get("prediction", ""),
                "correct": bool(cap.get("correct", False)),
            })

X = np.asarray(all_vectors, dtype=np.float64)

if X.ndim != 2 or X.shape[1] != 128:
    raise RuntimeError(f"Beklenen [N,128], bulunan: {X.shape}")

pca = PCA(n_components=3)
Z = pca.fit_transform(X)
evr = pca.explained_variance_ratio_ * 100.0

for r in records:
    s = r["start"]
    e = s + r["count"]
    r["xyz"] = Z[s:e]

# ---------------------------------------------------------------------
# 2) GLOBAL KÜP SINIRLARI
# ---------------------------------------------------------------------
mins = Z.min(axis=0)
maxs = Z.max(axis=0)
center = (mins + maxs) / 2
span = float(np.max(maxs - mins))
half = span * 0.58 if span > 0 else 1.0

ranges = [
    [float(center[i] - half), float(center[i] + half)]
    for i in range(3)
]

# ---------------------------------------------------------------------
# 3) FRAME ÜRETİMİ
# ---------------------------------------------------------------------
frame_keys = []
for cp in CHECKPOINTS:
    if not any((cp, k) in captures for k in KINDS):
        continue
    for _, _, stage_name in STAGES:
        if any(r["checkpoint"] == cp and r["stage"] == stage_name for r in records):
            frame_keys.append((cp, stage_name))

def traces_for(cp, stage_name):
    traces = []

    for kind in KINDS:
        match = next(
            (r for r in records
             if r["checkpoint"] == cp
             and r["kind"] == kind
             and r["stage"] == stage_name),
            None
        )

        if match is None:
            traces.append(go.Scatter3d(
                x=[], y=[], z=[],
                mode="markers",
                name=kind
            ))
            continue

        xyz = match["xyz"]
        hover = []
        for i, tok in enumerate(match["tokens"]):
            hover.append(
                f"{kind}<br>"
                f"token #{i}: {tok}<br>"
                f"checkpoint: {cp}<br>"
                f"aşama: {stage_name}<br>"
                f"doğru: {match['correct']}"
            )

        traces.append(go.Scatter3d(
            x=xyz[:, 0],
            y=xyz[:, 1],
            z=xyz[:, 2],
            mode="markers+text",
            text=match["tokens"],
            textposition="top center",
            hovertext=hover,
            hoverinfo="text",
            marker=dict(size=5, opacity=0.78),
            name=kind,
        ))

    return traces

first_cp, first_stage = frame_keys[0]
initial = traces_for(first_cp, first_stage)

frames = []
for cp, stage_name in frame_keys:
    frames.append(go.Frame(
        data=traces_for(cp, stage_name),
        name=f"{cp}|{stage_name}",
        layout=go.Layout(
            title=dict(
                text=f"PolyDiv Şeffaf Küp — {cp} — {stage_name}<br>"
                     f"<sup>Gerçek uzay: 128D | Ortak PCA: 3D | "
                     f"PC1+PC2+PC3={evr.sum():.1f}% varyans</sup>"
            )
        )
    ))

steps = []
for cp, stage_name in frame_keys:
    fname = f"{cp}|{stage_name}"
    steps.append({
        "method": "animate",
        "args": [[fname], {
            "mode": "immediate",
            "frame": {"duration": 0, "redraw": True},
            "transition": {"duration": 0}
        }],
        "label": f"{cp} · {stage_name}"
    })

fig = go.Figure(data=initial, frames=frames)

fig.update_layout(
    title=(
        f"PolyDiv Şeffaf Küp — {first_cp} — {first_stage}<br>"
        f"<sup>Gerçek uzay: 128D | Ortak PCA: 3D | "
        f"PC1={evr[0]:.1f}% · PC2={evr[1]:.1f}% · PC3={evr[2]:.1f}%</sup>"
    ),
    scene=dict(
        xaxis=dict(title=f"PC1 ({evr[0]:.1f}%)", range=ranges[0],
                   showbackground=False, showgrid=True),
        yaxis=dict(title=f"PC2 ({evr[1]:.1f}%)", range=ranges[1],
                   showbackground=False, showgrid=True),
        zaxis=dict(title=f"PC3 ({evr[2]:.1f}%)", range=ranges[2],
                   showbackground=False, showgrid=True),
        aspectmode="cube",
        bgcolor="rgba(0,0,0,0)"
    ),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    legend=dict(title="Örnek türü"),
    margin=dict(l=0, r=0, b=120, t=90),
    sliders=[{
        "active": 0,
        "currentvalue": {"prefix": "Durum: "},
        "pad": {"t": 50},
        "steps": steps
    }],
    updatemenus=[{
        "type": "buttons",
        "showactive": False,
        "x": 0.0,
        "y": -0.05,
        "buttons": [
            {
                "label": "▶ Oynat",
                "method": "animate",
                "args": [None, {
                    "fromcurrent": True,
                    "frame": {"duration": 850, "redraw": True},
                    "transition": {"duration": 150}
                }]
            },
            {
                "label": "⏸ Durdur",
                "method": "animate",
                "args": [[None], {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": False},
                    "transition": {"duration": 0}
                }]
            }
        ]
    }]
)

html_path = OUT / "POLYDIV_128D_to_3D_seffaf_kup.html"
fig.write_html(
    html_path,
    include_plotlyjs=True,
    full_html=True
)

# ---------------------------------------------------------------------
# 4) PCA BİLGİSİ + FRAME MANİFEST
# ---------------------------------------------------------------------
manifest = {
    "real_dimension": 128,
    "visual_dimension": 3,
    "pca_explained_variance_percent": {
        "PC1": float(evr[0]),
        "PC2": float(evr[1]),
        "PC3": float(evr[2]),
        "total_3d": float(evr.sum()),
    },
    "important_note": (
        "3D noktalar modelin gerçek koordinatları değildir. "
        "Bütün checkpoint ve aşamalar tek ortak PCA dönüşümü ile "
        "128D'den 3D'ye projekte edilmiştir."
    ),
    "frames": [
        {"checkpoint": cp, "stage": stage}
        for cp, stage in frame_keys
    ],
    "html": str(html_path),
}

with (OUT / "kup_manifest.json").open("w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print("=" * 78)
print("PolyDiv ŞEFFAF KÜP HAZIR")
print("=" * 78)
print("Gerçek model uzayı : 128D")
print("Görsel uzay        : PCA 3D")
print(f"PC1                : {evr[0]:.2f}%")
print(f"PC2                : {evr[1]:.2f}%")
print(f"PC3                : {evr[2]:.2f}%")
print(f"3D toplam varyans  : {evr.sum():.2f}%")
print("Frame sayısı       :", len(frame_keys))
print()
print("HTML:")
print(html_path)
print()
print("JSON:")
print(OUT / "kup_manifest.json")
