# -*- coding: utf-8 -*-
"""
PolyDiv Polynomial Division
04_rontgen.py

Amaç:
- Drive'daki checkpointleri sırayla yükler.
- Bir ID ve bir OOD örneği seçer.
- Her checkpointte modelin tahminini kaydeder.
- Attention / MLP / residual aktivasyonlarını .pt dosyalarına çıkarır.
- Sonuçları CSV ve JSON olarak özetler.

Bu script eğitim yapmaz; sadece modeli "röntgenler".
"""

from __future__ import annotations

import csv
import json
import random
import sys
import importlib.util
from pathlib import Path

import torch

# ------------------------------------------------------------
# YOLLAR
# ------------------------------------------------------------
BASE = Path("/content/POLY_DIVISION_COLAB")
MODEL_FILE = BASE / "02_model.py"
DATA_DIR = BASE / "data"
CKPT_DIR = Path("/content/drive/MyDrive/POLY_DIVISION/checkpoints")
OUT_DIR = Path("/content/drive/MyDrive/POLY_DIVISION/rontgen")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------
# 02_model.py dinamik import
# ------------------------------------------------------------
spec = importlib.util.spec_from_file_location("poly_model", MODEL_FILE)
poly_model = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = poly_model
spec.loader.exec_module(poly_model)

TinyPolyTransformer = poly_model.TinyPolyTransformer
ModelConfig = poly_model.ModelConfig

PAD_ID = poly_model.PAD_ID
BOS_ID = poly_model.BOS_ID
EOS_ID = poly_model.EOS_ID
ANS_ID = poly_model.ANS_ID

encode = poly_model.encode
decode = poly_model.decode

# ------------------------------------------------------------
# Yardımcılar
# ------------------------------------------------------------
def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def make_prompt(question):
    return [BOS_ID] + encode(question) + [ANS_ID]

@torch.no_grad()
def generate_answer(model, question, max_new_tokens=64):
    model.eval()
    ids = make_prompt(question)
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    for _ in range(max_new_tokens):
        logits, _ = model(x, cache_activations=False)
        nxt = int(torch.argmax(logits[0, -1]).item())
        x = torch.cat(
            [x, torch.tensor([[nxt]], device=DEVICE, dtype=torch.long)],
            dim=1
        )
        if nxt == EOS_ID or x.size(1) >= model.cfg.max_seq_len:
            break

    gen = x[0, len(ids):].tolist()
    if EOS_ID in gen:
        gen = gen[:gen.index(EOS_ID)]
    return decode(gen)

def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=DEVICE)

    cfg_dict = ckpt.get("config", {})
    try:
        cfg = ModelConfig(**cfg_dict)
    except Exception:
        cfg = ModelConfig()

    model = TinyPolyTransformer(cfg).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt

def find_example(model, rows, want_correct=True, max_scan=500):
    """
    ID için doğru çözülen örnek, OOD için yanlış çözülen örnek bulur.
    Sabit seed ile tekrarlanabilir seçim.
    """
    rng = random.Random(123)
    pool = rows[:]
    rng.shuffle(pool)

    for r in pool[:max_scan]:
        pred = generate_answer(model, r["input_text"])
        ok = pred == r["target_text"]
        if ok == want_correct:
            return {
                "input_text": r["input_text"],
                "target_text": r["target_text"],
                "prediction": pred,
                "correct": ok
            }
    raise RuntimeError("Uygun örnek bulunamadı.")

@torch.no_grad()
def capture_prompt(model, question):
    ids = make_prompt(question)
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    logits, cache = model(x, cache_activations=True)

    out = {
        "input_ids": x.detach().cpu(),
        "tokens": [decode([i]) if i not in (BOS_ID, ANS_ID) else
                   ("<BOS>" if i == BOS_ID else "<ANS>") for i in ids],
        "last_logits": logits[0, -1].detach().cpu(),
        "layers": []
    }

    for li, layer_cache in enumerate(cache):
        layer_out = {"layer": li}

        # 02_model.py'nin cache anahtarları
        for key in ["attn_out", "attn_weights", "mlp_out", "resid_post"]:
            if key in layer_cache and layer_cache[key] is not None:
                layer_out[key] = layer_cache[key].detach().cpu()

        out["layers"].append(layer_out)

    return out

# ------------------------------------------------------------
# Checkpoint listesi
# ------------------------------------------------------------
candidate_ckpts = [
    ("step0000", CKPT_DIR / "checkpoint_000000.pt"),
    ("step1000", CKPT_DIR / "checkpoint_001000.pt"),
    ("step2000", CKPT_DIR / "checkpoint_002000.pt"),
    ("step3000", CKPT_DIR / "checkpoint_003000.pt"),
    ("step4000", CKPT_DIR / "checkpoint_004000.pt"),
    ("best", CKPT_DIR / "best.pt"),
]

candidate_ckpts = [(name, p) for name, p in candidate_ckpts if p.exists()]

if not candidate_ckpts:
    raise FileNotFoundError(f"Checkpoint bulunamadı: {CKPT_DIR}")

print("=" * 76)
print("PolyDiv RÖNTGEN — CHECKPOINT AKTİVASYON ÇIKARMA")
print("=" * 76)
print("Device:", DEVICE)
print("Checkpointler:")
for n, p in candidate_ckpts:
    print(" ", n, "->", p.name)

# ------------------------------------------------------------
# Veri
# ------------------------------------------------------------
test_id = read_csv(DATA_DIR / "test_id.csv")
test_ood = read_csv(DATA_DIR / "test_ood.csv")

# Örnekleri best model ile seç
best_path = CKPT_DIR / "best.pt"
if not best_path.exists():
    best_path = candidate_ckpts[-1][1]

best_model, _ = load_model(best_path)

id_ex = find_example(best_model, test_id, want_correct=True)
ood_ex = find_example(best_model, test_ood, want_correct=False)

examples = {
    "ID": id_ex,
    "OOD": ood_ex
}

with open(OUT_DIR / "selected_examples.json", "w", encoding="utf-8") as f:
    json.dump(examples, f, ensure_ascii=False, indent=2)

print("\nSEÇİLEN ID:")
print("  soru :", id_ex["input_text"])
print("  hedef:", id_ex["target_text"])
print("  best :", id_ex["prediction"])

print("\nSEÇİLEN OOD:")
print("  soru :", ood_ex["input_text"])
print("  hedef:", ood_ex["target_text"])
print("  best :", ood_ex["prediction"])

# ------------------------------------------------------------
# Her checkpointte aynı iki örneği röntgenle
# ------------------------------------------------------------
summary_rows = []

for ckpt_name, ckpt_path in candidate_ckpts:
    print(f"\n--- {ckpt_name} ---")
    model, ckpt = load_model(ckpt_path)

    for kind, ex in examples.items():
        pred = generate_answer(model, ex["input_text"])
        correct = pred == ex["target_text"]

        capture = capture_prompt(model, ex["input_text"])
        capture["question"] = ex["input_text"]
        capture["target"] = ex["target_text"]
        capture["prediction"] = pred
        capture["correct"] = correct
        capture["checkpoint"] = ckpt_name

        out_file = OUT_DIR / f"{ckpt_name}_{kind}.pt"
        torch.save(capture, out_file)

        summary_rows.append({
            "checkpoint": ckpt_name,
            "kind": kind,
            "question": ex["input_text"],
            "target": ex["target_text"],
            "prediction": pred,
            "correct": int(correct),
            "file": str(out_file)
        })

        print(f"  {kind:3s} | {'DOĞRU' if correct else 'YANLIŞ'}")
        print("      tahmin:", pred)

# ------------------------------------------------------------
# CSV özet
# ------------------------------------------------------------
summary_csv = OUT_DIR / "rontgen_summary.csv"
with open(summary_csv, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    writer.writeheader()
    writer.writerows(summary_rows)

print("\n" + "=" * 76)
print("RÖNTGEN TAMAMLANDI")
print("=" * 76)
print("Çıktı klasörü:", OUT_DIR)
print("Özet CSV      :", summary_csv)
print("Örnekler      :", OUT_DIR / "selected_examples.json")
print("\nOluşması beklenen dosyalar:")
for p in sorted(OUT_DIR.glob("*.pt")):
    print(" ", p.name)
