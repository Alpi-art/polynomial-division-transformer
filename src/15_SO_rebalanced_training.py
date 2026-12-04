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
CKPT = ROOT / "checkpoints" / "best.pt"
OUT = ROOT / "so_rebalanced_training"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA / "train.csv"
ID_FILE = DATA / "test_id.csv"
OOD_FILE = DATA / "test_ood.csv"

SEED = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_PER_SO_REGION = 40
REHEARSAL_N = 320
STEPS = 300
BATCH_SIZE = 16
LR = 3e-4
EVAL_N_ID = 100
EVAL_N_OOD = 100

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("=" * 78)
print("15 SO REBALANCED TRAINING")
print("=" * 78)
print("DEVICE:", DEVICE)


# ------------------------------------------------------------
# 1) Model yükle
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# 2) SO yardımcıları
# ------------------------------------------------------------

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
        df["num_steps"] = df["quotient"].apply(lambda s: max(1, str(s).count("x")))
    df["divisor_degree"] = df["divisor"].apply(degree_from_text)
    df["coeff_pressure"] = df.apply(
        lambda r: coeff_pressure(r["dividend"], r["divisor"], r["quotient"], r["remainder"]),
        axis=1,
    )
    df["remainder_nonzero"] = df["remainder"].apply(lambda x: int(str(x).strip() not in ["0", "0.0", ""]))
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


# ------------------------------------------------------------
# 3) OOD-only SO bölgeleri için sentetik veri üret
# ------------------------------------------------------------

target_regions = [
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


def make_one_for_region(sig, max_tries=500):
    want_C = int(sig[2])
    want_E = int(sig[4])
    want_F = int(sig[5])

    for _ in range(max_tries):
        qdeg = rng.choice([4, 5])
        q = make_q(qdeg, want_C, want_E)
        c = rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
        r = 0 if want_F == 0 else rng.choice([-5, -3, -1, 1, 3, 5])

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


synth_rows = []
for sig in target_regions:
    for _ in range(N_PER_SO_REGION):
        r = make_one_for_region(sig)
        r["source"] = "SO_SYNTH"
        synth_rows.append(r)

synth = pd.DataFrame(synth_rows)

print()
print("Sentetik SO takviye veri:", len(synth))
print(synth["SO_signature"].value_counts().sort_index().to_string())


# ------------------------------------------------------------
# 4) Rehearsal: eski eğitimden küçük örnek
# ------------------------------------------------------------

rehearsal = train_raw.sample(min(REHEARSAL_N, len(train_raw)), random_state=SEED).copy()
rehearsal["source"] = "REHEARSAL"

train_mix = pd.concat([
    rehearsal[["input_text", "target_text", "source"]],
    synth[["input_text", "target_text", "source", "SO_signature"]],
], ignore_index=True)

train_mix.to_csv(OUT / "so_rebalanced_train_mix.csv", index=False)
synth.to_csv(OUT / "so_synthetic_ood_regions.csv", index=False)


# ------------------------------------------------------------
# 5) Tokenize + fine-tune
# ------------------------------------------------------------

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

    # hedeften önceki prediction'ları loss dışı bırak
    for i in range(min(prompt_len - 1, len(y))):
        y[i] = -100

    return x, y


items = []
skipped = 0
for _, r in train_mix.iterrows():
    it = make_lm_item(r["input_text"], r["target_text"])
    if it is None:
        skipped += 1
    else:
        items.append(it)

print()
print("Train item:", len(items), "Skipped:", skipped)


def make_batch(batch):
    max_len = max(len(x) for x, y in batch)
    X = torch.full((len(batch), max_len), int(PAD_ID), dtype=torch.long, device=DEVICE)
    Y = torch.full((len(batch), max_len), -100, dtype=torch.long, device=DEVICE)

    for i, (x, y) in enumerate(batch):
        X[i, :len(x)] = torch.tensor(x, dtype=torch.long, device=DEVICE)
        Y[i, :len(y)] = torch.tensor(y, dtype=torch.long, device=DEVICE)

    return X, Y


optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
loss_log = []

model.train()

for step in range(1, STEPS + 1):
    batch = rng.sample(items, min(BATCH_SIZE, len(items)))
    X, Y = make_batch(batch)

    optimizer.zero_grad(set_to_none=True)
    logits = get_logits(model(X))
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), Y.reshape(-1), ignore_index=-100)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    loss_log.append({"step": step, "loss": float(loss.detach().cpu())})

    if step % 50 == 0:
        print("step", step, "loss", round(loss_log[-1]["loss"], 4))

model.eval()

pd.DataFrame(loss_log).to_csv(OUT / "training_loss.csv", index=False)

ft_ckpt = OUT / "so_finetuned.pt"
torch.save({
    "model_state": model.state_dict(),
    "config": cfg_dict,
    "source_checkpoint": str(CKPT),
    "steps": STEPS,
    "lr": LR,
    "target_regions": target_regions,
}, ft_ckpt)

print("Fine-tuned checkpoint:", ft_ckpt)


# ------------------------------------------------------------
# 6) Eval: ID/OOD
# ------------------------------------------------------------

def read_eval(path, split, n):
    df = pd.read_csv(path).sample(n, random_state=SEED).reset_index(drop=True)
    df["split"] = split
    return df

eval_df = pd.concat([
    read_eval(ID_FILE, "ID", min(EVAL_N_ID, len(pd.read_csv(ID_FILE)))),
    read_eval(OOD_FILE, "OOD", min(EVAL_N_OOD, len(pd.read_csv(OOD_FILE)))),
], ignore_index=True)

eval_df = assign_so(eval_df)

rows = []

print()
print("Fine-tuned eval başlıyor...")

for i, r in eval_df.iterrows():
    pred = greedy_predict(r["input_text"], r["target_text"])
    corr = int(norm_answer(pred) == norm_answer(r["target_text"]))

    row = dict(r)
    row["pred_text"] = pred
    row["correct"] = corr
    rows.append(row)

    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{len(eval_df)}")

res = pd.DataFrame(rows)

summary = (
    res.groupby("split")
    .agg(n=("correct", "size"), correct=("correct", "sum"), accuracy=("correct", "mean"),
         occupied_regions=("SO_signature", "nunique"))
    .reset_index()
)

region_summary = (
    res.groupby(["split", "SO_signature"])
    .agg(n=("correct", "size"), correct=("correct", "sum"), accuracy=("correct", "mean"))
    .reset_index()
    .sort_values(["split", "SO_signature"])
)

res.to_csv(OUT / "eval_after_finetune_example_level.csv", index=False)
summary.to_csv(OUT / "eval_after_finetune_summary.csv", index=False)
region_summary.to_csv(OUT / "eval_after_finetune_by_SO_region.csv", index=False)

plt.figure(figsize=(7, 5))
plt.bar(summary["split"], summary["accuracy"],
        color=["tab:blue" if x == "ID" else "tab:orange" for x in summary["split"]])
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("After SO Rebalanced Fine-tune")
plt.tight_layout()
plt.savefig(OUT / "after_finetune_ID_vs_OOD_accuracy.png", dpi=180)
plt.close()

manifest = {
    "method": "SO_rebalanced_training",
    "source_checkpoint": str(CKPT),
    "fine_tuned_checkpoint": str(ft_ckpt),
    "target_regions": target_regions,
    "n_per_so_region": N_PER_SO_REGION,
    "rehearsal_n": REHEARSAL_N,
    "steps": STEPS,
    "batch_size": BATCH_SIZE,
    "lr": LR,
    "thresholds": thr,
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

print()
print("=" * 78)
print("AFTER FINE-TUNE SUMMARY")
print("=" * 78)
print(summary.to_string(index=False))

print()
print("=" * 78)
print("AFTER FINE-TUNE BY SO REGION")
print("=" * 78)
print(region_summary.to_string(index=False))

print()
print("=" * 78)
print("YANLIŞ OOD İLK 10")
print("=" * 78)
bad_ood = res[(res["split"] == "OOD") & (res["correct"] == 0)]
cols = ["source_row", "SO_signature", "input_text", "target_text", "pred_text"]
if len(bad_ood):
    print(bad_ood[cols].head(10).to_string(index=False))
else:
    print("OOD yanlış yok.")

print()
print("Çıktı klasörü:", OUT)
for p in sorted(OUT.iterdir()):
    print(" ", p.name)
