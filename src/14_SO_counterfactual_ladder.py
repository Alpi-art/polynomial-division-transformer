from __future__ import annotations

import re
import sys
import json
import random
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
DATA = ROOT / "data"
MODEL_FILE = ROOT / "02_model.py"
CKPT = ROOT / "checkpoints" / "best.pt"
PREV13 = ROOT / "so_region_accuracy" / "so_accuracy_example_level.csv"
OUT = ROOT / "so_counterfactual_ladder"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA / "train.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 14
N_PER_DEGREE_PROFILE = 5

print("=" * 78)
print("14 SO COUNTERFACTUAL LADDER")
print("=" * 78)
print("ROOT:", ROOT)
print("PREV13:", PREV13.exists(), PREV13)
print("MODEL:", MODEL_FILE.exists(), MODEL_FILE)
print("CKPT:", CKPT.exists(), CKPT)
print("DEVICE:", DEVICE)


# ============================================================
# 1) Model yükle
# ============================================================

spec = importlib.util.spec_from_file_location("poly_model", MODEL_FILE)
poly_model = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = poly_model
spec.loader.exec_module(poly_model)

TinyPolyTransformer = poly_model.TinyPolyTransformer
ModelConfig = poly_model.ModelConfig
BOS_ID = poly_model.BOS_ID
ANS_ID = poly_model.ANS_ID
encode = poly_model.encode
decode = poly_model.decode

EOS_ID = getattr(poly_model, "EOS_ID", None)
PAD_ID = getattr(poly_model, "PAD_ID", None)

try:
    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
except TypeError:
    ckpt = torch.load(CKPT, map_location=DEVICE)

cfg_dict = ckpt.get("config", {})
try:
    cfg = ModelConfig(**cfg_dict)
except Exception:
    cfg = ModelConfig()

model = TinyPolyTransformer(cfg).to(DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()

BLOCK_SIZE = (
    getattr(cfg, "block_size", None)
    or getattr(cfg, "max_seq_len", None)
    or getattr(cfg, "context_length", None)
    or 128
)

print("BLOCK_SIZE:", BLOCK_SIZE)


def get_logits(out):
    if isinstance(out, tuple):
        return out[0]
    return out


def normalize_answer(s):
    s = str(s)
    s = s.replace("−", "-").replace("–", "-")
    s = re.sub(r"\s+", "", s)
    return s.strip()


@torch.no_grad()
def greedy_predict(prompt, target_text=None):
    ids = [BOS_ID] + encode(str(prompt)) + [ANS_ID]
    prompt_len = len(ids)

    if target_text is not None:
        max_new = max(16, min(220, len(encode(str(target_text))) + 30))
    else:
        max_new = 160

    stop_ids = set()
    for z in [EOS_ID, PAD_ID, BOS_ID]:
        if z is not None:
            stop_ids.add(int(z))

    for _ in range(max_new):
        x_ids = ids[-int(BLOCK_SIZE):]
        x = torch.tensor([x_ids], dtype=torch.long, device=DEVICE)
        logits = get_logits(model(x))
        next_id = int(torch.argmax(logits[0, -1]).item())

        if next_id in stop_ids:
            break

        ids.append(next_id)

    pred_ids = ids[prompt_len:]

    try:
        return decode(pred_ids)
    except Exception:
        return "".join(str(x) for x in pred_ids)


# ============================================================
# 2) Polinom yardımcıları
# ============================================================

def poly_clean(coeffs):
    return {int(k): int(v) for k, v in coeffs.items() if int(v) != 0}


def poly_mul_x_plus_c(q_coeffs, c):
    """
    dividend = quotient * (x + c)
    q_coeffs: degree -> coeff
    """
    out = {}
    for deg, coef in q_coeffs.items():
        out[deg + 1] = out.get(deg + 1, 0) + coef
        out[deg] = out.get(deg, 0) + coef * c
    return poly_clean(out)


def poly_add_const(coeffs, r):
    out = dict(coeffs)
    out[0] = out.get(0, 0) + int(r)
    return poly_clean(out)


def format_poly(coeffs):
    coeffs = poly_clean(coeffs)
    if not coeffs:
        return "0"

    parts = []
    for deg in sorted(coeffs.keys(), reverse=True):
        coef = coeffs[deg]
        sign = "-" if coef < 0 else "+"
        a = abs(coef)

        if deg == 0:
            body = str(a)
        elif deg == 1:
            if a == 1:
                body = "x"
            else:
                body = f"{a}*x"
        else:
            if a == 1:
                body = f"x^{deg}"
            else:
                body = f"{a}*x^{deg}"

        parts.append((sign, body))

    first_sign, first_body = parts[0]
    s = ("-" if first_sign == "-" else "") + first_body

    for sign, body in parts[1:]:
        s += sign + body

    return s


def make_divisor(c):
    """
    x + c biçimi.
    c negatifse x-3 gibi yazar.
    """
    if c == 0:
        return "x"
    if c > 0:
        return f"x+{c}"
    return f"x{c}"


def coeff_numbers(s):
    return [int(x) for x in re.findall(r"-?\d+", str(s))]


def degree_from_text(s):
    s = str(s).replace("^", "**")
    degs = []
    for m in re.finditer(r"x\s*\*\*\s*(\d+)", s):
        degs.append(int(m.group(1)))
    if "x" in s:
        degs.append(1)
    return max(degs) if degs else 0


def coeff_pressure_texts(*texts):
    nums = []
    for t in texts:
        nums.extend(coeff_numbers(t))
    return int(sum(abs(x) for x in nums)) if nums else 0


def remainder_nonzero_text(r):
    try:
        return int(int(r) != 0)
    except Exception:
        return int(str(r).strip() not in ["0", ""])


# ============================================================
# 3) TRAIN q75 eşikleri
# ============================================================

train = pd.read_csv(TRAIN_FILE)

def enrich_existing(df):
    df = df.copy()

    if "dividend_degree" not in df.columns:
        df["dividend_degree"] = df["dividend"].apply(degree_from_text)

    if "quotient_degree" not in df.columns:
        df["quotient_degree"] = df["quotient"].apply(degree_from_text)

    if "num_steps" not in df.columns:
        if "target_steps_text" in df.columns:
            df["num_steps"] = df["target_steps_text"].astype(str).apply(lambda x: max(1, x.count("\n") + 1))
        else:
            df["num_steps"] = 0

    df["divisor_degree"] = df["divisor"].apply(degree_from_text) if "divisor" in df.columns else 0

    if "coeff_pressure" not in df.columns:
        def cp(row):
            vals = []
            for c in ["dividend", "divisor", "quotient", "remainder"]:
                if c in row.index:
                    vals.append(str(row[c]))
            return coeff_pressure_texts(*vals)
        df["coeff_pressure"] = df.apply(cp, axis=1)

    if "remainder_nonzero" not in df.columns:
        df["remainder_nonzero"] = df["remainder"].apply(remainder_nonzero_text) if "remainder" in df.columns else 0

    return df


train_e = enrich_existing(train)

thresholds = {
    "dividend_degree": float(train_e["dividend_degree"].quantile(0.75)),
    "quotient_degree": float(train_e["quotient_degree"].quantile(0.75)),
    "num_steps": float(train_e["num_steps"].quantile(0.75)),
    "divisor_degree": float(train_e["divisor_degree"].quantile(0.75)),
    "coeff_pressure": float(train_e["coeff_pressure"].quantile(0.75)),
}

print()
print("SO eşikleri / TRAIN q75")
for k, v in thresholds.items():
    print(f"{k:18s}: {v}")


def assign_so(df):
    df = df.copy()

    df["A_high_dividend_degree"] = (df["dividend_degree"] > thresholds["dividend_degree"]).astype(int)
    df["B_high_quotient_degree"] = (df["quotient_degree"] > thresholds["quotient_degree"]).astype(int)
    df["C_long_num_steps"] = (df["num_steps"] > thresholds["num_steps"]).astype(int)
    df["D_high_divisor_degree"] = (df["divisor_degree"] > thresholds["divisor_degree"]).astype(int)
    df["E_high_coeff_pressure"] = (df["coeff_pressure"] > thresholds["coeff_pressure"]).astype(int)
    df["F_remainder_nonzero"] = df["remainder_nonzero"].astype(int)

    bits = [
        "A_high_dividend_degree",
        "B_high_quotient_degree",
        "C_long_num_steps",
        "D_high_divisor_degree",
        "E_high_coeff_pressure",
        "F_remainder_nonzero",
    ]

    df["SO_signature"] = df[bits].astype(str).agg("".join, axis=1)

    # A ve B veri içinde birlikte hareket ettiği için makro bit: AB
    df["G_AB_high"] = ((df["A_high_dividend_degree"] == 1) & (df["B_high_quotient_degree"] == 1)).astype(int)

    macro_bits = [
        "G_AB_high",
        "C_long_num_steps",
        "E_high_coeff_pressure",
        "F_remainder_nonzero",
    ]

    df["SO_macro_signature"] = df[macro_bits].astype(str).agg("".join, axis=1)

    return df, bits, macro_bits


# ============================================================
# 4) 13 sonucundan gözlenen merdiven
# ============================================================

observed_summary = pd.DataFrame()

if PREV13.exists():
    obs = pd.read_csv(PREV13)
    obs, _, macro_bits = assign_so(obs)

    observed_summary = (
        obs.groupby(["SO_macro_signature", "SO_signature", "split", "region_type"])
        .agg(
            n=("correct", "size"),
            correct=("correct", "sum"),
            accuracy=("correct", "mean"),
            mean_dividend_degree=("dividend_degree", "mean"),
            mean_quotient_degree=("quotient_degree", "mean"),
            mean_num_steps=("num_steps", "mean"),
            mean_coeff_pressure=("coeff_pressure", "mean"),
        )
        .reset_index()
        .sort_values(["SO_macro_signature", "split"])
    )

    observed_summary.to_csv(OUT / "observed_SO_macro_ladder_from_13.csv", index=False)

    print()
    print("=" * 78)
    print("OBSERVED SO MACRO LADDER — 13 sonucundan")
    print("=" * 78)
    print(observed_summary.to_string(index=False))
else:
    print()
    print("13 sonucu bulunamadı; observed ladder atlandı.")


# ============================================================
# 5) Kontrollü sentetik polinom merdiveni üret
# ============================================================

rng = random.Random(SEED)

def make_quotient_coeffs(q_degree, profile):
    coeffs = {}

    if profile == "LOW_COEFF_R0":
        choices = [-1, 1]
        lead_choices = [-1, 1]
    elif profile == "HIGH_COEFF_R1":
        choices = [-5, -4, 4, 5]
        lead_choices = [-5, 5]
    else:
        choices = [-2, -1, 1, 2]
        lead_choices = [-2, 2]

    for d in range(q_degree + 1):
        coeffs[d] = rng.choice(choices)

    coeffs[q_degree] = rng.choice(lead_choices)
    return poly_clean(coeffs)


synthetic_rows = []
profiles = ["LOW_COEFF_R0", "HIGH_COEFF_R1"]

for profile in profiles:
    for qdeg in range(0, 6):
        for j in range(N_PER_DEGREE_PROFILE):
            c = rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
            r = 0 if profile == "LOW_COEFF_R0" else rng.choice([-5, -3, -1, 1, 3, 5])

            q_coeffs = make_quotient_coeffs(qdeg, profile)
            dividend_coeffs = poly_add_const(poly_mul_x_plus_c(q_coeffs, c), r)

            quotient = format_poly(q_coeffs)
            dividend = format_poly(dividend_coeffs)
            divisor = make_divisor(c)
            remainder = str(r)

            input_text = f"DIV({dividend},{divisor})"
            target_text = f"Q={quotient};R={remainder}"

            synthetic_rows.append({
                "split": "SYNTH",
                "profile": profile,
                "q_degree_control": qdeg,
                "input_text": input_text,
                "target_text": target_text,
                "dividend": dividend,
                "divisor": divisor,
                "quotient": quotient,
                "remainder": remainder,
                "dividend_degree": degree_from_text(dividend),
                "quotient_degree": qdeg,
                "divisor_degree": 1,
                "num_steps": qdeg + 1,
                "coeff_pressure": coeff_pressure_texts(dividend, divisor, quotient, remainder),
                "remainder_nonzero": int(r != 0),
            })


syn = pd.DataFrame(synthetic_rows)
syn, so_bits, macro_bits = assign_so(syn)

print()
print("Sentetik örnek sayısı:", len(syn))


# ============================================================
# 6) Sentetik merdivende model tahmini
# ============================================================

preds = []

print()
print("Sentetik tahminler alınıyor...")

for i, row in syn.iterrows():
    pred = greedy_predict(row["input_text"], row["target_text"])
    exact = int(normalize_answer(pred) == normalize_answer(row["target_text"]))

    preds.append({
        "pred_text": pred,
        "pred_norm": normalize_answer(pred),
        "target_norm": normalize_answer(row["target_text"]),
        "correct": exact,
    })

    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{len(syn)}")

syn = pd.concat([syn.reset_index(drop=True), pd.DataFrame(preds)], axis=1)


# ============================================================
# 7) Sentetik özet
# ============================================================

synthetic_degree_summary = (
    syn.groupby(["profile", "q_degree_control"])
    .agg(
        n=("correct", "size"),
        correct=("correct", "sum"),
        accuracy=("correct", "mean"),
        mean_dividend_degree=("dividend_degree", "mean"),
        mean_num_steps=("num_steps", "mean"),
        mean_coeff_pressure=("coeff_pressure", "mean"),
    )
    .reset_index()
)

synthetic_region_summary = (
    syn.groupby(["SO_macro_signature", "SO_signature", "profile"])
    .agg(
        n=("correct", "size"),
        correct=("correct", "sum"),
        accuracy=("correct", "mean"),
        mean_q_degree=("q_degree_control", "mean"),
        mean_coeff_pressure=("coeff_pressure", "mean"),
    )
    .reset_index()
    .sort_values(["SO_macro_signature", "profile"])
)

syn.to_csv(OUT / "synthetic_ladder_example_level.csv", index=False)
synthetic_degree_summary.to_csv(OUT / "synthetic_accuracy_by_degree.csv", index=False)
synthetic_region_summary.to_csv(OUT / "synthetic_accuracy_by_SO_region.csv", index=False)


# ============================================================
# 8) Grafikler
# ============================================================

plt.figure(figsize=(8, 5))
for profile in profiles:
    sub = synthetic_degree_summary[synthetic_degree_summary["profile"] == profile]
    plt.plot(
        sub["q_degree_control"],
        sub["accuracy"],
        marker="o",
        linewidth=2,
        label=profile,
    )

plt.ylim(-0.05, 1.05)
plt.xlabel("Kontrollü quotient degree")
plt.ylabel("Exact-match accuracy")
plt.title("SO merdiveni: derece arttıkça model başarısı")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "synthetic_accuracy_by_degree.png", dpi=180)
plt.close()


plt.figure(figsize=(12, 5))
tmp = synthetic_region_summary.copy()
tmp["label"] = tmp["SO_macro_signature"] + "\n" + tmp["profile"]
x = np.arange(len(tmp))
plt.bar(x, tmp["accuracy"], color="tab:purple")
plt.xticks(x, tmp["label"], rotation=75)
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("Sentetik örneklerde SO macro bölgesine göre accuracy")
plt.tight_layout()
plt.savefig(OUT / "synthetic_accuracy_by_SO_macro_region.png", dpi=180)
plt.close()


# ============================================================
# 9) Rapor
# ============================================================

manifest = {
    "method": "SO_counterfactual_ladder",
    "meaning": "AB/C/E/F makro bitleriyle derece ve zorluk merdiveni",
    "thresholds": thresholds,
    "n_synthetic": int(len(syn)),
    "n_per_degree_profile": N_PER_DEGREE_PROFILE,
    "profiles": profiles,
    "so_bits": so_bits,
    "macro_bits": macro_bits,
    "checkpoint": str(CKPT),
    "device": str(DEVICE),
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print()
print("=" * 78)
print("SYNTHETIC DEGREE LADDER")
print("=" * 78)
print(synthetic_degree_summary.to_string(index=False))

print()
print("=" * 78)
print("SYNTHETIC SO REGION LADDER")
print("=" * 78)
print(synthetic_region_summary.to_string(index=False))

print()
print("=" * 78)
print("YANLIŞ SENTETİK ÖRNEKLERDEN İLK 12")
print("=" * 78)
bad = syn[syn["correct"] == 0]
cols = [
    "profile", "q_degree_control", "SO_macro_signature", "SO_signature",
    "input_text", "target_text", "pred_text"
]
if len(bad):
    print(bad[cols].head(12).to_string(index=False))
else:
    print("Sentetik yanlış yok.")

print()
print("Çıktı klasörü:", OUT)
for p in sorted(OUT.iterdir()):
    print(" ", p.name)
