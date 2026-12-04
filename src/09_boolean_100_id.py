# -*- coding: utf-8 -*-
"""
PolyDiv Polynomial Division
09_boolean_100_id.py

08_role_matched_boolean.py mantığını 100 farklı ID test sorusuna uygular.

Her soru için:
A = dividend ilk x <-> divisor x
B = dividend baş katsayı rakamı <-> divisor sabit rakamı

Her 3D PCA alt-uzayında:
cosine >= 0.80 -> VAR = 1
cosine <  0.80 -> YOK = 0

Her soru için 42 blokta 11/10/01/00 sayılır.
Sonra 100 ID sorusu üstünde:
- toplam blok sayıları
- soru başına ortalama
- kaç soruda en az bir 11 görüldü
- eşik duyarlılığı 0.70 / 0.80 / 0.90
çıkarılır.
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

ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
PROJECT = Path("/content/POLY_DIVISION_COLAB")
RONTGEN = ROOT / "rontgen"
CKPT_DIR = ROOT / "checkpoints"
OUT = ROOT / "boolean_100_id"
OUT.mkdir(parents=True, exist_ok=True)

MODEL_FILE = PROJECT / "02_model.py"
DATA_FILE = PROJECT / "data" / "test_id.csv"

N_QUESTIONS = 100
SEED = 42
THRESHOLD = 0.80
SENSITIVITY = [0.70, 0.80, 0.90]

CHECKPOINTS = ["step0000", "step1000", "step2000", "step3000", "step4000", "best"]
STAGES = [
    (0, "attn_out",   "L0 Attention"),
    (0, "mlp_out",    "L0 MLP"),
    (0, "resid_post", "L0 Residual"),
    (1, "attn_out",   "L1 Attention"),
    (1, "mlp_out",    "L1 MLP"),
    (1, "resid_post", "L1 Residual"),
]

# ---------------------------------------------------------------------
# 02_model.py import
# ---------------------------------------------------------------------
spec = importlib.util.spec_from_file_location("poly_model", MODEL_FILE)
poly_model = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = poly_model
spec.loader.exec_module(poly_model)

TinyPolyTransformer = poly_model.TinyPolyTransformer
ModelConfig = poly_model.ModelConfig
BOS_ID = poly_model.BOS_ID
ANS_ID = poly_model.ANS_ID
encode = poly_model.encode

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def load_capture(cp, kind):
    p = RONTGEN / f"{cp}_{kind}.pt"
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
        raise ValueError(f"2D matris bekleniyordu: {a.shape}")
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
    raise ValueError("Virgül tokenı bulunamadı")

def find_role_positions(tokens):
    comma = find_comma(tokens)
    left = list(range(2, comma))
    right = list(range(comma + 1, len(tokens)))

    dividend_x = next((i for i in left if tokens[i] == "x"), None)
    divisor_x = next((i for i in right if tokens[i] == "x"), None)

    if dividend_x is None or divisor_x is None:
        raise ValueError("x rolü bulunamadı")

    dividend_lead_digit = next(
        (i for i in left if i < dividend_x and str(tokens[i]).isdigit()),
        None
    )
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
        raise ValueError(f"Eksik rol: {roles}")

    return roles

def state(score, threshold):
    return 1 if score >= threshold else 0

def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def ids_to_tokens(ids):
    toks = []
    for i in ids:
        if i == BOS_ID:
            toks.append("<BOS>")
        elif i == ANS_ID:
            toks.append("<ANS>")
        else:
            toks.append(poly_model.decode([i]))
    return toks

# ---------------------------------------------------------------------
# 1) Ortak PCA fit — önceki röntgen aktivasyonlarından
# ---------------------------------------------------------------------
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
    raise RuntimeError(f"[N,128] bekleniyordu, bulunan: {X.shape}")

pca = PCA(n_components=128)
pca.fit(X)

BLOCKS = [(i, i + 3) for i in range(0, 126, 3)]

# ---------------------------------------------------------------------
# 2) Best modeli yükle
# ---------------------------------------------------------------------
best_path = CKPT_DIR / "best.pt"
ckpt = torch.load(best_path, map_location=DEVICE)

cfg_dict = ckpt.get("config", {})
try:
    cfg = ModelConfig(**cfg_dict)
except Exception:
    cfg = ModelConfig()

model = TinyPolyTransformer(cfg).to(DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()

# ---------------------------------------------------------------------
# 3) 100 ID soru seç
# ---------------------------------------------------------------------
rows = read_csv(DATA_FILE)
rng = random.Random(SEED)
sample = rng.sample(rows, N_QUESTIONS)

# ---------------------------------------------------------------------
# 4) Her soruda L1 Residual çıkar ve Boolean say
# ---------------------------------------------------------------------
question_rows = []
block_rows = []
grand = defaultdict(int)
questions_with_11 = 0

@torch.no_grad()
def capture_question(question):
    ids = [BOS_ID] + encode(question) + [ANS_ID]
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    _, cache = model(x, cache_activations=True)

    tokens = ids_to_tokens(ids)
    resid = as_matrix(cache[1]["resid_post"])
    n = min(len(tokens), len(resid))
    tokens = tokens[:n]
    resid = resid[:n]

    roles = find_role_positions(tokens)
    pc = pca.transform(resid)

    return tokens, roles, pc

for qi, r in enumerate(sample, start=1):
    question = r["input_text"]
    target = r["target_text"]

    try:
        tokens, roles, pc = capture_question(question)
    except Exception as e:
        question_rows.append({
            "question_index": qi,
            "question": question,
            "target": target,
            "status": "ERROR",
            "error": str(e),
            "11": "",
            "10": "",
            "01": "",
            "00": "",
        })
        continue

    counts = defaultdict(int)

    for bi, (s, e) in enumerate(BLOCKS, start=1):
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

        counts[code] += 1
        grand[code] += 1

        block_rows.append({
            "question_index": qi,
            "question": question,
            "target": target,
            "block": bi,
            "pc_start": s + 1,
            "pc_end": e,
            "cos_A": cos_a,
            "A_VAR": a,
            "cos_B": cos_b,
            "B_VAR": b,
            "state": code,
        })

    if counts["11"] > 0:
        questions_with_11 += 1

    question_rows.append({
        "question_index": qi,
        "question": question,
        "target": target,
        "status": "OK",
        "error": "",
        "11": counts["11"],
        "10": counts["10"],
        "01": counts["01"],
        "00": counts["00"],
    })

# ---------------------------------------------------------------------
# 5) CSV çıktıları
# ---------------------------------------------------------------------
questions_csv = OUT / "100_id_question_summary.csv"
with questions_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=question_rows[0].keys())
    w.writeheader()
    w.writerows(question_rows)

blocks_csv = OUT / "100_id_all_blocks.csv"
with blocks_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=block_rows[0].keys())
    w.writeheader()
    w.writerows(block_rows)

# ---------------------------------------------------------------------
# 6) Threshold sensitivity
# ---------------------------------------------------------------------
sens_rows = []

for threshold in SENSITIVITY:
    totals = defaultdict(int)

    for qi, r in enumerate(sample, start=1):
        question = r["input_text"]

        try:
            tokens, roles, pc = capture_question(question)
        except Exception:
            continue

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
            totals[code] += 1

    valid = sum(totals[s] for s in ["11", "10", "01", "00"])

    for s in ["11", "10", "01", "00"]:
        sens_rows.append({
            "threshold": threshold,
            "state": s,
            "count": totals[s],
            "percent": 100.0 * totals[s] / valid if valid else np.nan,
        })

sens_csv = OUT / "100_id_threshold_sensitivity.csv"
with sens_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=sens_rows[0].keys())
    w.writeheader()
    w.writerows(sens_rows)

# ---------------------------------------------------------------------
# 7) Grafik
# ---------------------------------------------------------------------
states = ["11", "10", "01", "00"]
vals = [grand[s] for s in states]

plt.figure(figsize=(9, 6))
plt.bar(states, vals)
plt.xlabel("Boolean durum")
plt.ylabel("Toplam 3D blok sayısı")
plt.title(
    f"100 ID soru — rol eşlenmiş Boolean analiz\n"
    f"A: dividend ilk x ↔ divisor x | "
    f"B: baş katsayı rakamı ↔ divisor sabit rakamı | "
    f"cos ≥ {THRESHOLD:.2f} = VAR"
)
plt.tight_layout()
plot_path = OUT / "100_id_boolean_counts.png"
plt.savefig(plot_path, dpi=190)
plt.close()

# ---------------------------------------------------------------------
# 8) JSON özet
# ---------------------------------------------------------------------
ok_questions = sum(1 for r in question_rows if r["status"] == "OK")
valid_blocks = ok_questions * len(BLOCKS)

manifest = {
    "questions_requested": N_QUESTIONS,
    "questions_analyzed": ok_questions,
    "blocks_per_question": len(BLOCKS),
    "total_valid_blocks": valid_blocks,
    "threshold": THRESHOLD,
    "relation_A": "dividend_first_x <-> divisor_x",
    "relation_B": "dividend_lead_digit <-> divisor_const_digit",
    "counts": {s: int(grand[s]) for s in states},
    "percents": {
        s: (100.0 * grand[s] / valid_blocks if valid_blocks else None)
        for s in states
    },
    "questions_with_at_least_one_11": questions_with_11,
    "question_rate_with_11_percent": (
        100.0 * questions_with_11 / ok_questions if ok_questions else None
    ),
    "files": {
        "question_summary": str(questions_csv),
        "all_blocks": str(blocks_csv),
        "threshold_sensitivity": str(sens_csv),
        "plot": str(plot_path),
    }
}

with (OUT / "100_id_manifest.json").open("w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------
# 9) Ekran özeti
# ---------------------------------------------------------------------
print("=" * 78)
print("100 ID BOOLEAN ANALİZİ")
print("=" * 78)
print("Soru sayısı              :", N_QUESTIONS)
print("Başarıyla analiz edilen  :", ok_questions)
print("Soru başına 3D blok      :", len(BLOCKS))
print("Toplam geçerli blok      :", valid_blocks)
print("VAR eşiği                :", THRESHOLD)
print()

for s in states:
    pct = 100.0 * grand[s] / valid_blocks if valid_blocks else 0.0
    print(f"{s}: {grand[s]:5d} blok  ({pct:6.2f}%)")

print()
print("En az bir 11 içeren soru :", questions_with_11)
if ok_questions:
    print("Oran                     :", f"{100.0*questions_with_11/ok_questions:.2f}%")

print()
print("Üretilen dosyalar:")
for p in sorted(OUT.iterdir()):
    if p.is_file():
        print(" ", p.name)
