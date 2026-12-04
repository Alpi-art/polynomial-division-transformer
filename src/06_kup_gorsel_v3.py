# -*- coding: utf-8 -*-
"""
PolyDiv Polynomial Division
06_kup_gorsel_v3.py

V3:
- Gerçek röntgen verilerini kullanır.
- Ortak PCA ile 128D -> 3D.
- Küpün 12 kenarı + saydam yüzleri.
- Fareyle serbest döndürme.
- Hazır kamera butonları:
  Ön, Arka, Sol, Sağ, Üst, Alt, İzometrik.
- ID/OOD renkleri:
  ID = mavi
  OOD = turuncu/kırmızı
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
import plotly.graph_objects as go

ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
RONTGEN = ROOT / "rontgen"
OUT = ROOT / "kup_v3"
OUT.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = ["step0000", "step1000", "step2000", "step3000", "step4000", "best"]
KINDS = ["ID", "OOD"]

STAGES = [
    (0, "attn_out",   "L0 Attention"),
    (0, "mlp_out",    "L0 MLP"),
    (0, "resid_post", "L0 Residual"),
    (1, "attn_out",   "L1 Attention"),
    (1, "mlp_out",    "L1 MLP"),
    (1, "resid_post", "L1 Residual"),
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
    raise FileNotFoundError(f"Röntgen dosyaları bulunamadı: {RONTGEN}")

# ------------------------------------------------------------
# ORTAK PCA
# ------------------------------------------------------------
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
                "stage": stage_name,
                "tokens": list(tokens[:n]),
                "start": start,
                "count": n,
                "correct": bool(cap.get("correct", False)),
                "question": cap.get("question", ""),
                "target": cap.get("target", ""),
                "prediction": cap.get("prediction", ""),
            })

X = np.asarray(all_vectors, dtype=np.float64)
pca = PCA(n_components=3)
Z = pca.fit_transform(X)
evr = pca.explained_variance_ratio_ * 100

for r in records:
    s = r["start"]
    r["xyz"] = Z[s:s+r["count"]]

# ------------------------------------------------------------
# KÜP SINIRLARI
# ------------------------------------------------------------
mins = Z.min(axis=0)
maxs = Z.max(axis=0)
center = (mins + maxs) / 2
span = float(np.max(maxs - mins))
half = span * 0.60 if span > 0 else 1.0

xmin, xmax = center[0]-half, center[0]+half
ymin, ymax = center[1]-half, center[1]+half
zmin, zmax = center[2]-half, center[2]+half

def cube_edges():
    v = {
        "000": (xmin, ymin, zmin), "001": (xmin, ymin, zmax),
        "010": (xmin, ymax, zmin), "011": (xmin, ymax, zmax),
        "100": (xmax, ymin, zmin), "101": (xmax, ymin, zmax),
        "110": (xmax, ymax, zmin), "111": (xmax, ymax, zmax),
    }
    edges = [
        ("000","001"),("000","010"),("000","100"),
        ("001","011"),("001","101"),
        ("010","011"),("010","110"),
        ("100","101"),("100","110"),
        ("011","111"),("101","111"),("110","111"),
    ]
    out = []
    for a,b in edges:
        x0,y0,z0 = v[a]
        x1,y1,z1 = v[b]
        out.append(go.Scatter3d(
            x=[x0,x1], y=[y0,y1], z=[z0,z1],
            mode="lines",
            line=dict(color="rgba(80,80,80,0.95)", width=5),
            hoverinfo="skip",
            showlegend=False
        ))
    return out

def cube_faces():
    x = [xmin,xmin,xmin,xmin,xmax,xmax,xmax,xmax]
    y = [ymin,ymin,ymax,ymax,ymin,ymin,ymax,ymax]
    z = [zmin,zmax,zmin,zmax,zmin,zmax,zmin,zmax]
    i = [0,0,0,1,4,4,2,2,0,1,4,5]
    j = [1,2,4,3,5,6,3,6,1,5,6,7]
    k = [3,4,5,7,6,7,7,3,5,7,7,3]
    return go.Mesh3d(
        x=x,y=y,z=z,i=i,j=j,k=k,
        color="lightblue",
        opacity=0.05,
        hoverinfo="skip",
        showlegend=False
    )

# ------------------------------------------------------------
# NOKTA TRACE
# ------------------------------------------------------------
frame_keys = []
for cp in CHECKPOINTS:
    for _,_,stage in STAGES:
        if any(r["checkpoint"] == cp and r["stage"] == stage for r in records):
            frame_keys.append((cp,stage))

def find_record(cp, kind, stage):
    return next((r for r in records
                 if r["checkpoint"]==cp and r["kind"]==kind and r["stage"]==stage), None)

def point_trace(cp, kind, stage):
    r = find_record(cp, kind, stage)
    if r is None:
        return go.Scatter3d(x=[],y=[],z=[],mode="markers",name=kind)

    xyz = r["xyz"]
    hover = []
    for idx,tok in enumerate(r["tokens"]):
        hover.append(
            f"{kind}<br>"
            f"token #{idx}: {tok}<br>"
            f"checkpoint: {cp}<br>"
            f"aşama: {stage}<br>"
            f"doğru: {r['correct']}<br>"
            f"soru: {r['question']}<br>"
            f"hedef: {r['target']}<br>"
            f"tahmin: {r['prediction']}"
        )

    color = "royalblue" if kind == "ID" else "orangered"
    symbol = "circle" if kind == "ID" else "diamond"

    return go.Scatter3d(
        x=xyz[:,0], y=xyz[:,1], z=xyz[:,2],
        mode="markers+text",
        text=r["tokens"],
        textposition="top center",
        hovertext=hover,
        hoverinfo="text",
        marker=dict(size=5, opacity=0.85, color=color, symbol=symbol),
        name=kind
    )

first_cp, first_stage = frame_keys[0]

base = [cube_faces()]
base.extend(cube_edges())
base.append(point_trace(first_cp, "ID", first_stage))
base.append(point_trace(first_cp, "OOD", first_stage))

fig = go.Figure(data=base)

frames = []
for cp,stage in frame_keys:
    d = [cube_faces()]
    d.extend(cube_edges())
    d.append(point_trace(cp, "ID", stage))
    d.append(point_trace(cp, "OOD", stage))
    frames.append(go.Frame(
        data=d,
        name=f"{cp}|{stage}",
        layout=go.Layout(
            title=dict(
                text=f"PolyDiv Şeffaf Küp V3 — {cp} — {stage}<br>"
                     f"<sup>Gerçek uzay: 128D | Ortak PCA: 3D | "
                     f"3D varyans={evr.sum():.1f}%</sup>"
            )
        )
    ))
fig.frames = frames

steps = []
for cp,stage in frame_keys:
    fname=f"{cp}|{stage}"
    steps.append({
        "method":"animate",
        "args":[[fname],{
            "mode":"immediate",
            "frame":{"duration":0,"redraw":True},
            "transition":{"duration":0}
        }],
        "label":f"{cp} · {stage}"
    })

# ------------------------------------------------------------
# HAZIR KAMERA AÇILARI
# ------------------------------------------------------------
camera_buttons = [
    dict(
        label="Ön",
        method="relayout",
        args=[{"scene.camera": {"eye": {"x": 0, "y": -2.5, "z": 0},
                                  "up": {"x": 0, "y": 0, "z": 1}}}]
    ),
    dict(
        label="Arka",
        method="relayout",
        args=[{"scene.camera": {"eye": {"x": 0, "y": 2.5, "z": 0},
                                  "up": {"x": 0, "y": 0, "z": 1}}}]
    ),
    dict(
        label="Sol",
        method="relayout",
        args=[{"scene.camera": {"eye": {"x": -2.5, "y": 0, "z": 0},
                                  "up": {"x": 0, "y": 0, "z": 1}}}]
    ),
    dict(
        label="Sağ",
        method="relayout",
        args=[{"scene.camera": {"eye": {"x": 2.5, "y": 0, "z": 0},
                                  "up": {"x": 0, "y": 0, "z": 1}}}]
    ),
    dict(
        label="Üst",
        method="relayout",
        args=[{"scene.camera": {"eye": {"x": 0, "y": 0, "z": 2.5},
                                  "up": {"x": 0, "y": 1, "z": 0}}}]
    ),
    dict(
        label="Alt",
        method="relayout",
        args=[{"scene.camera": {"eye": {"x": 0, "y": 0, "z": -2.5},
                                  "up": {"x": 0, "y": -1, "z": 0}}}]
    ),
    dict(
        label="İzometrik",
        method="relayout",
        args=[{"scene.camera": {"eye": {"x": 1.65, "y": 1.45, "z": 1.25},
                                  "up": {"x": 0, "y": 0, "z": 1}}}]
    ),
]

fig.update_layout(
    title=(
        f"PolyDiv Şeffaf Küp V3 — {first_cp} — {first_stage}<br>"
        f"<sup>Gerçek uzay: 128D | Ortak PCA: 3D | "
        f"PC1={evr[0]:.1f}% · PC2={evr[1]:.1f}% · PC3={evr[2]:.1f}%</sup>"
    ),
    scene=dict(
        xaxis=dict(title=f"PC1 ({evr[0]:.1f}%)", range=[xmin,xmax], showbackground=False),
        yaxis=dict(title=f"PC2 ({evr[1]:.1f}%)", range=[ymin,ymax], showbackground=False),
        zaxis=dict(title=f"PC3 ({evr[2]:.1f}%)", range=[zmin,zmax], showbackground=False),
        aspectmode="cube",
        camera=dict(
            eye=dict(x=1.65,y=1.45,z=1.25),
            up=dict(x=0,y=0,z=1)
        ),
        bgcolor="rgba(0,0,0,0)"
    ),
    uirevision="KEEP_CAMERA",
    paper_bgcolor="white",
    margin=dict(l=0,r=0,b=165,t=95),
    legend=dict(title="Örnek türü"),
    sliders=[{
        "active":0,
        "currentvalue":{"prefix":"Durum: "},
        "pad":{"t":50},
        "steps":steps
    }],
    updatemenus=[
        {
            "type":"buttons",
            "showactive":False,
            "x":0,
            "y":-0.04,
            "buttons":[
                {
                    "label":"▶ Oynat",
                    "method":"animate",
                    "args":[None,{
                        "fromcurrent":True,
                        "frame":{"duration":850,"redraw":True},
                        "transition":{"duration":150}
                    }]
                },
                {
                    "label":"⏸ Durdur",
                    "method":"animate",
                    "args":[[None],{
                        "mode":"immediate",
                        "frame":{"duration":0,"redraw":False},
                        "transition":{"duration":0}
                    }]
                }
            ]
        },
        {
            "type":"buttons",
            "direction":"right",
            "showactive":True,
            "x":0.23,
            "y":-0.04,
            "buttons":camera_buttons
        }
    ]
)

html_path = OUT / "POLYDIV_128D_to_3D_seffaf_kup_V3.html"

fig.write_html(
    html_path,
    include_plotlyjs=True,
    full_html=True,
    config={
        "scrollZoom":True,
        "displaylogo":False,
        "responsive":True
    }
)

manifest = {
    "real_dimension":128,
    "visual_dimension":3,
    "frame_count":len(frame_keys),
    "colors":{
        "ID":"royalblue",
        "OOD":"orangered"
    },
    "camera_views":["Ön","Arka","Sol","Sağ","Üst","Alt","İzometrik"],
    "pca_explained_variance_percent":{
        "PC1":float(evr[0]),
        "PC2":float(evr[1]),
        "PC3":float(evr[2]),
        "total":float(evr.sum())
    },
    "html":str(html_path)
}

with (OUT / "kup_v3_manifest.json").open("w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print("="*78)
print("PolyDiv ŞEFFAF KÜP V3 HAZIR")
print("="*78)
print("Hazır kamera açıları: Ön, Arka, Sol, Sağ, Üst, Alt, İzometrik")
print("ID renk            : mavi")
print("OOD renk           : turuncu/kırmızı")
print("HTML:")
print(html_path)
