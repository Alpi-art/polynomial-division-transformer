from __future__ import annotations

import re, sys, json, random, importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


ROOT = Path("/content/drive/MyDrive/POLY_DIVISION")
DATA = ROOT / "data"
MODEL_FILE = ROOT / "02_model.py"
OLD_CKPT = ROOT / "checkpoints" / "best.pt"
OUT = ROOT / "so_balanced_from_scratch"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA / "train.csv"
ID_FILE = DATA / "test_id.csv"
OOD_FILE = DATA / "test_ood.csv"

SEED = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CPU'da uzun sürerse STEPS'i 1500 yap.
N_PER_REGION_TRAIN = 250
N_PER_REGION_VAL = 40
STEPS = 2500
BATCH_SIZE = 32
LR = 3e-4
EVAL_N_ID = 100
EVAL_N_OOD = 100

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 78)
print("16 SO BALANCED TRAIN FROM SCRATCH")
print("=" * 78)
print("DEVICE:", DEVICE)


# ============================================================
# 1) Model mimarisi
# ============================================================

spec = importlib.util.spec_from_file_location("poly_model", MODEL_FILE)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)

TinyPolyTransformer = m.TinyPolyTransformer
ModelConfig = m.ModelConfig
BOS_ID = m.BOS_ID
ANS_ID = m.ANS_ID
encode = m.encode
decode = m.decode
EOS_ID = getattr(m, "EOS_ID", None)
PAD_ID = getattr(m, "PAD_ID", 0) or 0

# best.pt sadece config için okunuyor; ağırlık yüklenmiyor.
try:
    old = torch.load(OLD_CKPT, map_location="cpu", weights_only=False)
except TypeError:
    old = torch.load(OLD_CKPT, map_location="cpu")

cfg_dict = old.get("config", {})
try:
    cfg = ModelConfig(**cfg_dict)
except Exception:
    cfg = ModelConfig()

model = TinyPolyTransformer(cfg).to(DEVICE)
model.train()

BLOCK_SIZE = (
    getattr(cfg, "block_size", None)
    or getattr(cfg, "max_seq_len", None)
    or getattr(cfg, "context_length", None)
    or 128
)

print("BLOCK_SIZE:", BLOCK_SIZE)


def get_logits(out):
    return out[0] if isinstance(out, tuple) else out


def norm_answer(s):
    s = str(s).replace("−", "-").replace("–", "-")
    return re.sub(r"\s+", "", s).strip()


@torch.no_grad()
def greedy_predict(prompt, target=None):
    ids = [BOS_ID] + encode(str(prompt)) + [ANS_ID]
    prompt_len = len(ids)

    max_new = 180 if target is None else max(16, min(220, len(encode(str(target))) + 30))
    stop_ids = {int(x) for x in [EOS_ID, PAD_ID, BOS_ID] if x is not None}

    for _ in range(max_new):
        x = torch.tensor([ids[-int(BLOCK_SIZE):]], dtype=torch.long, device=DEVICE)
        logits = get_logits(model(x))
        nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt in stop_ids:
            break
        ids.append(nxt)

    try:
        return decode(ids[prompt_len:])
    except Exception:
        return "".join(map(str, ids[prompt_len:]))


# ============================================================
# 2) Polinom + SO yardımcıları
# ============================================================

def degree_from_text(s):
    s = str(s).replace("^", "**")
    degs = [int(x) for x in re.findall(r"x\s*\*\*\s*(\d+)", s)]
    if "x" in s:
        degs.append(1)
    return max(degs) if degs else 0


def nums(s):
    return [int(x) for x in re.findall(r"-?\d+", str(s))]


def coeff_pressure(*texts):
    xs = []
    for t in texts:
        xs.extend(nums(t))
    return int(sum(abs(x) for x in xs)) if xs else 0


def poly_clean(p):
    return {int(k): int(v) for k, v in p.items() if int(v) != 0}


def poly_mul_x_plus_c(q, c):
    out = {}
    for d, a in q.items():
        out[d + 1] = out.get(d + 1, 0) + a
        out[d] = out.get(d, 0) + a * c
    return poly_clean(out)


def poly_add_const(p, r):
    out = dict(p)
    out[0] = out.get(0, 0) + int(r)
    return poly_clean(out)


def fmt_poly(p):
    p = poly_clean(p)
    if not p:
        return "0"

    parts = []
    for d in sorted(p, reverse=True):
        a = p[d]
        sign = "-" if a < 0 else "+"
        aa = abs(a)

        if d == 0:
            body = str(aa)
        elif d == 1:
            body = "x" if aa == 1 else f"{aa}*x"
        else:
            body = f"x^{d}" if aa == 1 else f"{aa}*x^{d}"

        parts.append((sign, body))

    s = ("-" if parts[0][0] == "-" else "") + parts[0][1]
    for sign, body in parts[1:]:
        s += sign + body
    return s


def fmt_divisor(c):
    return f"x+{c}" if c > 0 else f"x{c}"


def enrich(df):
    df = df.copy()

    if "dividend_degree" not in df.columns:
        df["dividend_degree"] = df["dividend"].apply(degree_from_text)

    if "quotient_degree" not in df.columns:
        df["quotient_degree"] = df["quotient"].apply(degree_from_text)

    if "num_steps" not in df.columns:
        df["num_steps"] = df["quotient"].astype(str).apply(lambda s: max(1, s.count("x")))

    df["divisor_degree"] = df["divisor"].apply(degree_from_text)

    df["coeff_pressure"] = df.apply(
        lambda r: coeff_pressure(r["dividend"], r["divisor"], r["quotient"], r["remainder"]),
        axis=1,
    )

    df["remainder_nonzero"] = df["remainder"].apply(
        lambda x: int(str(x).strip() not in ["0", "0.0", ""])
    )

    return df


train_raw = pd.read_csv(TRAIN_FILE)
train_e = enrich(train_raw)

thr = {
    "dividend_degree": float(train_e["dividend_degree"].quantile(0.75)),
    "quotient_degree": float(train_e["quotient_degree"].quantile(0.75)),
    "num_steps": float(train_e["num_steps"].quantile(0.75)),
    "divisor_degree": float(train_e["divisor_degree"].quantile(0.75)),
    "coeff_pressure": float(train_e["coeff_pressure"].quantile(0.75)),
}

print("SO eşikleri:", thr)


def assign_so(df):
    df = enrich(df)
    df["A"] = (df["dividend_degree"] > thr["dividend_degree"]).astype(int)
    df["B"] = (df["quotient_degree"] > thr["quotient_degree"]).astype(int)
    df["C"] = (df["num_steps"] > thr["num_steps"]).astype(int)
    df["D"] = (df["divisor_degree"] > thr["divisor_degree"]).astype(int)
    df["E"] = (df["coeff_pressure"] > thr["coeff_pressure"]).astype(int)
    df["F"] = df["remainder_nonzero"].astype(int)
    df["SO_signature"] = df[["A", "B", "C", "D", "E", "F"]].astype(str).agg("".join, axis=1)
    return df


# ============================================================
# 3) SO dengeli veri üret
# ============================================================

target_regions = [
    # ID tarafı
    "000000", "000001", "000010", "000011",
    # OOD tarafı
    "110000", "110001", "110010", "110011",
    "111000", "111001", "111010", "111011",
]

rng = random.Random(SEED)


def make_q(qdeg, want_C, want_E):
    if want_C:
        degrees = list(range(qdeg + 1))
    else:
        possible = list(range(qdeg))
        k = rng.choice([1, 2, 3])
        degrees = [qdeg] + rng.sample(possible, min(k, len(possible)))

    q = {}
    for d in degrees:
        if want_E:
            q[d] = rng.choice([-5, -4, 4, 5])
        else:
            q[d] = rng.choice([-1, 1])

    return poly_clean(q)


def make_one_for_region(sig, max_tries=1000):
    A = int(sig[0])
    C = int(sig[2])
    E = int(sig[4])
    Fbit = int(sig[5])

    for _ in range(max_tries):
        if A == 1:
            qdeg = rng.choice([4, 5])
        else:
            qdeg = rng.choice([0, 1, 2, 3])

        q = make_q(qdeg, C, E)

        if E:
            c = rng.choice([-5, -4, -3, 3, 4, 5])
        else:
            c = rng.choice([-2, -1, 1, 2])

        r = 0 if Fbit == 0 else rng.choice([-5, -3, -1, 1, 3, 5])

        quotient = fmt_poly(q)
        divisor = fmt_divisor(c)
        dividend = fmt_poly(poly_add_const(poly_mul_x_plus_c(q, c), r))
        remainder = str(r)

        row = pd.DataFrame([{
            "input_text": f"DIV({dividend},{divisor})",
            "target_text": f"Q={quotient};R={remainder}",
            "dividend": dividend,
            "divisor": divisor,
            "quotient": quotient,
            "remainder": remainder,
            "num_steps": len(q),
        }])

        so = assign_so(row).iloc[0]
        if so["SO_signature"] == sig:
            return dict(so)

    raise RuntimeError(f"Region üretilemedi: {sig}")


def build_dataset(n_per_region, label):
    rows = []
    for sig in target_regions:
        for _ in range(n_per_region):
            r = make_one_for_region(sig)
            r["source"] = label
            rows.append(r)
    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


train_bal = build_dataset(N_PER_REGION_TRAIN, "SO_BAL_TRAIN")
val_bal = build_dataset(N_PER_REGION_VAL, "SO_BAL_VAL")

train_bal.to_csv(OUT / "so_balanced_train.csv", index=False)
val_bal.to_csv(OUT / "so_balanced_val.csv", index=False)

print()
print("SO balanced train:", len(train_bal))
print(train_bal["SO_signature"].value_counts().sort_index().to_string())


# ============================================================
# 4) LM dataset
# ============================================================

def make_lm_item(prompt, target):
    ids = [BOS_ID] + encode(str(prompt)) + [ANS_ID]
    prompt_len = len(ids)
    ids += encode(str(target))

    if EOS_ID is not None:
        ids += [EOS_ID]

    if len(ids) < 3 or len(ids) > int(BLOCK_SIZE):
        return None

    x = ids[:-1]
    y = ids[1:]

    # y[prompt_len-1] ilk hedef tokenidir; öncesini loss dışı bırak.
    for i in range(min(prompt_len - 1, len(y))):
        y[i] = -100

    return x, y


items = []
skipped = 0

for _, r in train_bal.iterrows():
    it = make_lm_item(r["input_text"], r["target_text"])
    if it is None:
        skipped += 1
    else:
        items.append(it)

print("Train items:", len(items), "Skipped:", skipped)


def make_batch(batch):
    max_len = max(len(x) for x, y in batch)

    X = torch.full((len(batch), max_len), int(PAD_ID), dtype=torch.long, device=DEVICE)
    Y = torch.full((len(batch), max_len), -100, dtype=torch.long, device=DEVICE)

    for i, (x, y) in enumerate(batch):
        X[i, :len(x)] = torch.tensor(x, dtype=torch.long, device=DEVICE)
        Y[i, :len(y)] = torch.tensor(y, dtype=torch.long, device=DEVICE)

    return X, Y


# ============================================================
# 5) Sıfırdan eğitim
# ============================================================

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
loss_log = []

for step in range(1, STEPS + 1):
    batch = rng.sample(items, min(BATCH_SIZE, len(items)))
    X, Y = make_batch(batch)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    logits = get_logits(model(X))
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        Y.reshape(-1),
        ignore_index=-100,
    )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    loss_log.append({"step": step, "loss": float(loss.detach().cpu())})

    if step % 100 == 0:
        print("step", step, "loss", round(loss_log[-1]["loss"], 4))

pd.DataFrame(loss_log).to_csv(OUT / "training_loss.csv", index=False)

ckpt_path = OUT / "so_balanced_from_scratch.pt"
torch.save({
    "model_state": model.state_dict(),
    "config": cfg_dict,
    "steps": STEPS,
    "lr": LR,
    "target_regions": target_regions,
    "note": "trained from random initialization on SO-balanced synthetic regions",
}, ckpt_path)

print("Checkpoint:", ckpt_path)


# ============================================================
# 6) Evaluation
# ============================================================

def eval_df(df, name):
    model.eval()
    rows = []

    for i, r in df.iterrows():
        pred = greedy_predict(r["input_text"], r["target_text"])
        target_norm = norm_answer(r["target_text"])
        pred_norm = norm_answer(pred)

        row = dict(r)
        row["eval_set"] = name
        row["pred_text"] = pred
        row["exact"] = int(pred_norm == target_norm)
        row["prefix"] = int(pred_norm.startswith(target_norm))
        rows.append(row)

        if (i + 1) % 50 == 0:
            print(f"  {name}: {i+1}/{len(df)}")

    return pd.DataFrame(rows)


id_eval = pd.read_csv(ID_FILE).sample(EVAL_N_ID, random_state=SEED).reset_index(drop=True)
ood_eval = pd.read_csv(OOD_FILE).sample(EVAL_N_OOD, random_state=SEED).reset_index(drop=True)

id_eval = assign_so(id_eval)
ood_eval = assign_so(ood_eval)

print()
print("Eval başlıyor...")
res_id = eval_df(id_eval, "ID")
res_ood = eval_df(ood_eval, "OOD")
res_val = eval_df(val_bal, "SO_BAL_VAL")

res = pd.concat([res_id, res_ood, res_val], ignore_index=True)

summary = (
    res.groupby("eval_set")
    .agg(
        n=("exact", "size"),
        exact_correct=("exact", "sum"),
        exact_accuracy=("exact", "mean"),
        prefix_correct=("prefix", "sum"),
        prefix_accuracy=("prefix", "mean"),
        occupied_regions=("SO_signature", "nunique"),
    )
    .reset_index()
)

region_summary = (
    res.groupby(["eval_set", "SO_signature"])
    .agg(
        n=("exact", "size"),
        exact_accuracy=("exact", "mean"),
        prefix_accuracy=("prefix", "mean"),
    )
    .reset_index()
    .sort_values(["eval_set", "SO_signature"])
)

res.to_csv(OUT / "eval_example_level.csv", index=False)
summary.to_csv(OUT / "eval_summary.csv", index=False)
region_summary.to_csv(OUT / "eval_by_SO_region.csv", index=False)

plt.figure(figsize=(8, 5))
plt.bar(summary["eval_set"], summary["exact_accuracy"], color=["tab:blue", "tab:orange", "tab:green"][:len(summary)])
plt.ylim(0, 1)
plt.ylabel("Exact accuracy")
plt.title("SO Balanced From Scratch")
plt.tight_layout()
plt.savefig(OUT / "eval_accuracy_summary.png", dpi=180)
plt.close()

manifest = {
    "method": "SO_balanced_train_from_scratch",
    "checkpoint": str(ckpt_path),
    "steps": STEPS,
    "batch_size": BATCH_SIZE,
    "lr": LR,
    "n_per_region_train": N_PER_REGION_TRAIN,
    "n_per_region_val": N_PER_REGION_VAL,
    "regions": target_regions,
    "thresholds": thr,
    "device": str(DEVICE),
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

print()
print("=" * 78)
print("EVAL SUMMARY")
print("=" * 78)
print(summary.to_string(index=False))

print()
print("=" * 78)
print("EVAL BY SO REGION")
print("=" * 78)
print(region_summary.to_string(index=False))

print()
print("=" * 78)
print("OOD YANLIŞ İLK 10")
print("=" * 78)
bad = res[(res["eval_set"] == "OOD") & (res["exact"] == 0)]
cols = ["SO_signature", "input_text", "target_text", "pred_text"]
print(bad[cols].head(10).to_string(index=False))

print()
print("Çıktı klasörü:", OUT)
for p in sorted(OUT.iterdir()):
    print(" ", p.name)
