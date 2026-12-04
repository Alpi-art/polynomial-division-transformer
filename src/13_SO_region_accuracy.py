from __future__ import annotations

import re
import sys
import json
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


# ============================================================
# 0) YOLLAR
# ============================================================

ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints" / "best.pt"
MODEL_FILE = ROOT / "02_model.py"
OUT = ROOT / "so_region_accuracy"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA / "train.csv"
ID_FILE = DATA / "test_id.csv"
OOD_FILE = DATA / "test_ood.csv"

N_ID = 100
N_OOD = 100
SEED = 13

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 78)
print("13 SO REGION ACCURACY")
print("=" * 78)
print("ROOT :", ROOT)
print("MODEL:", MODEL_FILE.exists(), MODEL_FILE)
print("CKPT :", CKPT.exists(), CKPT)
print("TRAIN:", TRAIN_FILE.exists(), TRAIN_FILE)
print("ID   :", ID_FILE.exists(), ID_FILE)
print("OOD  :", OOD_FILE.exists(), OOD_FILE)
print("DEVICE:", DEVICE)


# ============================================================
# 1) 02_model.py yükle
# ============================================================

if not MODEL_FILE.exists():
    raise FileNotFoundError(f"02_model.py bulunamadı: {MODEL_FILE}")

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


# ============================================================
# 2) Model yükle
# ============================================================

if not CKPT.exists():
    raise FileNotFoundError(f"Checkpoint bulunamadı: {CKPT}")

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
    or 256
)

print("BLOCK_SIZE:", BLOCK_SIZE)


def get_logits(out):
    """
    model(x) bazen logits, bazen (logits, cache) döndürebilir.
    """
    if isinstance(out, tuple):
        return out[0]
    return out


def normalize_answer(s):
    """
    Exact-match için gereksiz boşluk farkını azaltır.
    """
    s = str(s)
    s = s.replace("−", "-").replace("–", "-")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


@torch.no_grad()
def greedy_predict(prompt, target_text=None):
    """
    Causal model: <BOS> input_text <ANS> sonrası hedef metni üretir.
    """
    ids = [BOS_ID] + encode(str(prompt)) + [ANS_ID]
    prompt_len = len(ids)

    if target_text is not None:
        # hedef uzunluğa göre makul limit
        max_new = max(16, min(256, len(encode(str(target_text))) + 20))
    else:
        max_new = 160

    stop_ids = set()
    for z in [EOS_ID, PAD_ID, BOS_ID]:
        if z is not None:
            stop_ids.add(int(z))

    for _ in range(max_new):
        x_ids = ids[-int(BLOCK_SIZE):]
        x = torch.tensor([x_ids], dtype=torch.long, device=DEVICE)

        out = model(x)
        logits = get_logits(out)

        next_id = int(torch.argmax(logits[0, -1]).item())

        if next_id in stop_ids:
            break

        ids.append(next_id)

    pred_ids = ids[prompt_len:]

    try:
        pred = decode(pred_ids)
    except Exception:
        pred = "".join(str(x) for x in pred_ids)

    return pred


# ============================================================
# 3) Veri okuma
# ============================================================

def read_split(path, split):
    df = pd.read_csv(path)
    df["split"] = split
    df["source_row"] = np.arange(len(df))
    return df

train = read_split(TRAIN_FILE, "TRAIN")
id_df = read_split(ID_FILE, "ID")
ood_df = read_split(OOD_FILE, "OOD")

id_s = id_df.sample(min(N_ID, len(id_df)), random_state=SEED).reset_index(drop=True)
ood_s = ood_df.sample(min(N_OOD, len(ood_df)), random_state=SEED).reset_index(drop=True)

test = pd.concat([id_s, ood_s], ignore_index=True)

if "input_text" not in test.columns or "target_text" not in test.columns:
    raise ValueError(f"input_text / target_text kolonları yok. Kolonlar: {list(test.columns)}")

print()
print("Seçilen ID :", int((test["split"] == "ID").sum()))
print("Seçilen OOD:", int((test["split"] == "OOD").sum()))


# ============================================================
# 4) SO bölgesi hesaplama
# ============================================================

def norm_poly_text(s):
    s = str(s)
    s = s.replace("^", "**")
    s = s.replace("−", "-").replace("–", "-")
    return s

def degree_from_text(s):
    s = norm_poly_text(s)
    degs = []

    for m in re.finditer(r"x\s*\*\*\s*(\d+)", s):
        degs.append(int(m.group(1)))

    if "x" in s:
        degs.append(1)

    return max(degs) if degs else 0

def coeff_numbers(s):
    return [int(x) for x in re.findall(r"-?\d+", str(s))]

def coeff_pressure_row(row):
    fields = []
    for c in ["dividend", "divisor", "quotient", "remainder"]:
        if c in row.index:
            fields.append(str(row[c]))

    nums = []
    for f in fields:
        nums += coeff_numbers(f)

    return int(sum(abs(x) for x in nums)) if nums else 0

def remainder_nonzero(x):
    s = str(x).strip()
    if s in ["0", "0.0", "", "nan", "None"]:
        return 0
    nums = coeff_numbers(s)
    if not nums:
        return int(s not in ["0", ""])
    return int(any(n != 0 for n in nums))

def enrich(df):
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
    df["coeff_pressure"] = df.apply(coeff_pressure_row, axis=1)
    df["remainder_nonzero"] = df["remainder"].apply(remainder_nonzero) if "remainder" in df.columns else 0

    return df

train_e = enrich(train)
test_e = enrich(test)

thresholds = {
    "dividend_degree": float(train_e["dividend_degree"].quantile(0.75)),
    "quotient_degree": float(train_e["quotient_degree"].quantile(0.75)),
    "num_steps": float(train_e["num_steps"].quantile(0.75)),
    "divisor_degree": float(train_e["divisor_degree"].quantile(0.75)),
    "coeff_pressure": float(train_e["coeff_pressure"].quantile(0.75)),
}

SO_BITS = [
    ("A_high_dividend_degree", "dividend_degree", thresholds["dividend_degree"]),
    ("B_high_quotient_degree", "quotient_degree", thresholds["quotient_degree"]),
    ("C_long_num_steps", "num_steps", thresholds["num_steps"]),
    ("D_high_divisor_degree", "divisor_degree", thresholds["divisor_degree"]),
    ("E_high_coeff_pressure", "coeff_pressure", thresholds["coeff_pressure"]),
]

def assign_so_region(df):
    df = df.copy()

    for bit_name, col, thr in SO_BITS:
        df[bit_name] = (df[col] > thr).astype(int)

    df["F_remainder_nonzero"] = df["remainder_nonzero"].astype(int)

    bit_cols = [x[0] for x in SO_BITS] + ["F_remainder_nonzero"]

    df["SO_signature"] = df[bit_cols].astype(str).agg("".join, axis=1)

    def subset_name(row):
        xs = []
        for b in bit_cols:
            if int(row[b]) == 1:
                xs.append(b[0])
        return "{" + ",".join(xs) + "}"

    df["SO_subset"] = df.apply(subset_name, axis=1)
    df["SO_ones_count"] = df[bit_cols].sum(axis=1)

    return df, bit_cols

so_df, bit_cols = assign_so_region(test_e)

id_regions = set(so_df.loc[so_df["split"] == "ID", "SO_signature"])
ood_regions = set(so_df.loc[so_df["split"] == "OOD", "SO_signature"])

so_df["region_type"] = "shared"
so_df.loc[so_df["SO_signature"].isin(id_regions - ood_regions), "region_type"] = "id_only"
so_df.loc[so_df["SO_signature"].isin(ood_regions - id_regions), "region_type"] = "ood_only"


# ============================================================
# 5) Model tahmini
# ============================================================

pred_rows = []

print()
print("Tahminler alınıyor...")

for i, row in so_df.iterrows():
    prompt = row["input_text"]
    target = row["target_text"]

    pred = greedy_predict(prompt, target)

    correct = int(normalize_answer(pred) == normalize_answer(target))

    pred_rows.append({
        "pred_text": pred,
        "target_norm": normalize_answer(target),
        "pred_norm": normalize_answer(pred),
        "correct": correct,
    })

    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{len(so_df)}")

pred_df = pd.DataFrame(pred_rows)
so_df = pd.concat([so_df.reset_index(drop=True), pred_df], axis=1)


# ============================================================
# 6) Özet tablolar
# ============================================================

global_accuracy = (
    so_df.groupby(["split"])
    .agg(
        n=("correct", "size"),
        correct=("correct", "sum"),
        accuracy=("correct", "mean"),
        occupied_regions=("SO_signature", "nunique"),
    )
    .reset_index()
)

region_accuracy = (
    so_df.groupby(["SO_signature", "SO_subset", "region_type", "split"])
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
    .sort_values(["region_type", "split", "n"], ascending=[True, True, False])
)

region_pivot = (
    so_df.pivot_table(
        index=["SO_signature", "SO_subset", "region_type"],
        columns="split",
        values="correct",
        aggfunc=["size", "sum", "mean"],
        fill_value=0,
    )
)

# MultiIndex kolonları düzleştir
region_pivot.columns = [
    "_".join([str(x) for x in c if str(x) != ""])
    for c in region_pivot.columns
]
region_pivot = region_pivot.reset_index()

for c in ["size_ID", "size_OOD", "sum_ID", "sum_OOD", "mean_ID", "mean_OOD"]:
    if c not in region_pivot.columns:
        region_pivot[c] = 0

region_pivot = region_pivot.rename(columns={
    "size_ID": "id_n",
    "size_OOD": "ood_n",
    "sum_ID": "id_correct",
    "sum_OOD": "ood_correct",
    "mean_ID": "id_accuracy",
    "mean_OOD": "ood_accuracy",
})

region_pivot["total_n"] = region_pivot["id_n"] + region_pivot["ood_n"]
region_pivot = region_pivot.sort_values(
    ["region_type", "ood_n", "id_n"],
    ascending=[True, False, False],
)

region_type_accuracy = (
    so_df.groupby(["region_type", "split"])
    .agg(
        n=("correct", "size"),
        correct=("correct", "sum"),
        accuracy=("correct", "mean"),
        regions=("SO_signature", "nunique"),
    )
    .reset_index()
)


# ============================================================
# 7) Kaydet
# ============================================================

so_df.to_csv(OUT / "so_accuracy_example_level.csv", index=False)
global_accuracy.to_csv(OUT / "so_accuracy_global.csv", index=False)
region_accuracy.to_csv(OUT / "so_accuracy_by_region_long.csv", index=False)
region_pivot.to_csv(OUT / "so_accuracy_by_region_pivot.csv", index=False)
region_type_accuracy.to_csv(OUT / "so_accuracy_by_region_type.csv", index=False)

manifest = {
    "method": "SO_region_accuracy",
    "n_sets": len(bit_cols),
    "theoretical_regions": 2 ** len(bit_cols),
    "bit_cols": bit_cols,
    "thresholds": thresholds,
    "n_id": int((so_df["split"] == "ID").sum()),
    "n_ood": int((so_df["split"] == "OOD").sum()),
    "device": str(DEVICE),
    "checkpoint": str(CKPT),
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


# ============================================================
# 8) Grafikler
# ============================================================

plt.figure(figsize=(7, 5))
x = np.arange(len(global_accuracy))
plt.bar(
    global_accuracy["split"],
    global_accuracy["accuracy"],
    color=["tab:blue" if s == "ID" else "tab:orange" for s in global_accuracy["split"]],
)
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("Global Accuracy: ID vs OOD")
plt.tight_layout()
plt.savefig(OUT / "accuracy_ID_vs_OOD.png", dpi=180)
plt.close()


top = region_pivot.sort_values("total_n", ascending=False).head(16).copy()
plt.figure(figsize=(12, 6))
x = np.arange(len(top))
plt.bar(x - 0.18, top["id_accuracy"], width=0.36, label="ID acc", color="tab:blue")
plt.bar(x + 0.18, top["ood_accuracy"], width=0.36, label="OOD acc", color="tab:orange")
plt.xticks(x, top["SO_signature"], rotation=75)
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("SO bölgelerine göre accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "accuracy_by_SO_region.png", dpi=180)
plt.close()


# ============================================================
# 9) Konsol çıktısı
# ============================================================

print()
print("=" * 78)
print("GLOBAL ACCURACY")
print("=" * 78)
print(global_accuracy.to_string(index=False))

print()
print("=" * 78)
print("REGION TYPE ACCURACY")
print("=" * 78)
print(region_type_accuracy.to_string(index=False))

print()
print("=" * 78)
print("SO REGION PIVOT")
print("=" * 78)
show_cols = [
    "SO_signature", "SO_subset", "region_type",
    "id_n", "id_correct", "id_accuracy",
    "ood_n", "ood_correct", "ood_accuracy",
    "total_n",
]
print(region_pivot[show_cols].to_string(index=False))

print()
print("=" * 78)
print("YANLIŞ OOD ÖRNEKLERİNDEN İLK 10")
print("=" * 78)
bad_ood = so_df[(so_df["split"] == "OOD") & (so_df["correct"] == 0)]
cols = ["source_row", "SO_signature", "SO_subset", "input_text", "target_text", "pred_text"]
if len(bad_ood):
    print(bad_ood[cols].head(10).to_string(index=False))
else:
    print("OOD yanlış yok.")

print()
print("Çıktı klasörü:", OUT)
for p in sorted(OUT.iterdir()):
    print(" ", p.name)
