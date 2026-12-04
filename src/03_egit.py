# -*- coding: utf-8 -*-
"""
Polynomial Long Division
03_egit.py

T4 / Colab için eğitim betiği.

Özellikler
- GPU varsa otomatik CUDA kullanır.
- Decoder-only causal LM eğitimi yapar.
- Loss yalnız <ANS> sonrasındaki cevap tokenlarında hesaplanır.
- Checkpoint 0 ve belirli adımlarda checkpoint kaydeder.
- Validation loss ve exact-match üretim doğruluğu ölçer.
- Colab/elektrik koparsa latest.pt varsa oradan devam eder.
- Google Drive bağlıysa checkpointleri Drive'a yazar.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Dict

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import importlib.util

_MODEL_PATH = Path(__file__).resolve().parent / "02_model.py"
_spec = importlib.util.spec_from_file_location("poly_model", _MODEL_PATH)
poly_model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(poly_model)

TinyPolyTransformer = poly_model.TinyPolyTransformer
ModelConfig = poly_model.ModelConfig
PAD_ID = poly_model.PAD_ID
BOS_ID = poly_model.BOS_ID
EOS_ID = poly_model.EOS_ID
ANS_ID = poly_model.ANS_ID
encode = poly_model.encode
decode = poly_model.decode
make_sequence = poly_model.make_sequence

# ============================================================
# 0) AYARLAR
# ============================================================

SEED = 42
BATCH_SIZE = 128
MAX_STEPS = 5000
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
EVAL_EVERY = 250
VAL_BATCHES = 20
GEN_EVAL_SAMPLES = 200

CHECKPOINT_STEPS = {0, 100, 250, 500, 1000, 2000, 3000, 4000, 5000}

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"

# Drive bağlıysa oraya yaz; değilse /content içindeki proje klasörüne yaz.
DRIVE_ROOT = Path("/content/drive/MyDrive")
if DRIVE_ROOT.exists():
    CKPT_DIR = DRIVE_ROOT / "POLY_DIVISION" / "checkpoints"
else:
    CKPT_DIR = BASE / "checkpoints"

CKPT_DIR.mkdir(parents=True, exist_ok=True)
LATEST = CKPT_DIR / "latest.pt"
LOG_CSV = CKPT_DIR / "training_log.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 1) TEKRAR ÜRETİLEBİLİRLİK
# ============================================================

def seed_everything(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything()

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ============================================================
# 2) DATASET
# ============================================================

def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} bulunamadı.\n"
            f"Önce: !python 01_veri_uret.py"
        )
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class PolyDivisionDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        seq = make_sequence(r["input_text"], r["target_text"])

        # Teacher-forcing:
        # input  = seq[:-1]
        # target = seq[1:]
        x = seq[:-1]
        y = seq[1:]

        # Loss yalnız <ANS> sonrasındaki cevap tokenlarında.
        # y'deki ilk cevap tokenı, x içinde <ANS>'den sonraki pozisyondadır.
        ans_pos = x.index(ANS_ID)

        labels = [-100] * len(y)
        labels[ans_pos:] = y[ans_pos:]

        return {
            "input_ids": x,
            "labels": labels,
            "input_text": r["input_text"],
            "target_text": r["target_text"],
        }


def collate(batch):
    max_len = max(len(b["input_ids"]) for b in batch)

    xs, ys = [], []
    for b in batch:
        n = len(b["input_ids"])
        xs.append(b["input_ids"] + [PAD_ID] * (max_len - n))
        ys.append(b["labels"] + [-100] * (max_len - n))

    return {
        "input_ids": torch.tensor(xs, dtype=torch.long),
        "labels": torch.tensor(ys, dtype=torch.long),
        "input_text": [b["input_text"] for b in batch],
        "target_text": [b["target_text"] for b in batch],
    }


# ============================================================
# 3) LOSS
# ============================================================

def batch_loss(model, batch):
    input_ids = batch["input_ids"].to(DEVICE, non_blocking=True)
    labels = batch["labels"].to(DEVICE, non_blocking=True)

    logits, _ = model(input_ids, cache_activations=False)

    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100,
    )
    return loss


# ============================================================
# 4) GREEDY ÜRETİM
# ============================================================

@torch.no_grad()
def generate_answer(model, input_text: str, max_new_tokens: int = 64) -> str:
    model.eval()

    ids = [BOS_ID] + encode(input_text) + [ANS_ID]
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)

    for _ in range(max_new_tokens):
        logits, _ = model(x, cache_activations=False)
        next_id = int(torch.argmax(logits[0, -1], dim=-1).item())

        x = torch.cat(
            [x, torch.tensor([[next_id]], device=DEVICE, dtype=torch.long)],
            dim=1
        )

        if next_id == EOS_ID:
            break

        if x.size(1) >= model.cfg.max_seq_len:
            break

    generated = x[0, len(ids):].tolist()
    if EOS_ID in generated:
        generated = generated[:generated.index(EOS_ID)]

    return decode(generated)


# ============================================================
# 5) VALIDATION
# ============================================================

@torch.no_grad()
def evaluate_loss(model, loader, max_batches=VAL_BATCHES):
    model.eval()
    losses = []

    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        losses.append(float(batch_loss(model, batch).item()))

    model.train()
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def evaluate_exact_match(model, rows, n=GEN_EVAL_SAMPLES):
    model.eval()

    if len(rows) > n:
        rng = random.Random(12345)
        sample = rng.sample(rows, n)
    else:
        sample = rows

    correct = 0
    examples = []

    for r in sample:
        pred = generate_answer(model, r["input_text"])
        gold = r["target_text"]
        ok = pred == gold
        correct += int(ok)

        if len(examples) < 5:
            examples.append((r["input_text"], gold, pred, ok))

    model.train()
    return correct / max(1, len(sample)), examples


# ============================================================
# 6) CHECKPOINT
# ============================================================

def save_checkpoint(model, optimizer, step, best_val, elapsed):
    payload = {
        "step": step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": asdict(model.cfg),
        "best_val": best_val,
        "elapsed_seconds": elapsed,
        "seed": SEED,
    }

    numbered = CKPT_DIR / f"checkpoint_{step:06d}.pt"
    torch.save(payload, numbered)
    torch.save(payload, LATEST)

    print(f"  ✓ checkpoint: {numbered}")


def load_latest(model, optimizer):
    if not LATEST.exists():
        return 0, float("inf"), 0.0

    print(f"\nDEVAM CHECKPOINTİ BULUNDU: {LATEST}")
    ckpt = torch.load(LATEST, map_location=DEVICE)

    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])

    step = int(ckpt.get("step", 0))
    best_val = float(ckpt.get("best_val", float("inf")))
    elapsed = float(ckpt.get("elapsed_seconds", 0.0))

    print(f"  step={step} noktasından devam.")
    return step, best_val, elapsed


def append_log(row):
    new_file = not LOG_CSV.exists()
    with LOG_CSV.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step", "train_loss", "val_loss",
                "val_exact_match", "seconds_per_step",
                "elapsed_minutes"
            ]
        )
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# ============================================================
# 7) ANA EĞİTİM
# ============================================================

def main():
    print("=" * 76)
    print("TINY POLYDIV — T4 EĞİTİMİ")
    print("=" * 76)
    print("Device       :", DEVICE)
    if torch.cuda.is_available():
        print("GPU          :", torch.cuda.get_device_name(0))
        print("CUDA         :", torch.version.cuda)
    print("Checkpoint   :", CKPT_DIR)

    train_rows = read_csv_rows(DATA_DIR / "train.csv")
    val_rows = read_csv_rows(DATA_DIR / "val.csv")
    test_id_rows = read_csv_rows(DATA_DIR / "test_id.csv")
    test_ood_rows = read_csv_rows(DATA_DIR / "test_ood.csv")

    print("\nDATA:")
    print("  train   :", len(train_rows))
    print("  val     :", len(val_rows))
    print("  test-ID :", len(test_id_rows))
    print("  test-OOD:", len(test_ood_rows))

    train_ds = PolyDivisionDataset(train_rows)
    val_ds = PolyDivisionDataset(val_rows)

    pin = DEVICE.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=pin,
        collate_fn=collate,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=pin,
        collate_fn=collate,
    )

    cfg = ModelConfig()
    model = TinyPolyTransformer(cfg).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    start_step, best_val, previous_elapsed = load_latest(model, optimizer)

    if start_step == 0 and not (CKPT_DIR / "checkpoint_000000.pt").exists():
        save_checkpoint(model, optimizer, 0, best_val, previous_elapsed)

    model.train()

    iterator = iter(train_loader)
    step = start_step
    run_start = time.perf_counter()
    last_print_time = run_start
    last_print_step = step

    while step < MAX_STEPS:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        optimizer.zero_grad(set_to_none=True)

        loss = batch_loss(model, batch)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        step += 1

        # İlk 20 adımda ve sonra her 50 adımda hız/loss göster.
        if step <= 20 or step % 50 == 0:
            now = time.perf_counter()
            delta_s = now - last_print_time
            delta_steps = step - last_print_step
            sec_per_step = delta_s / max(1, delta_steps)

            total_elapsed = previous_elapsed + (now - run_start)

            print(
                f"step {step:5d}/{MAX_STEPS} | "
                f"train loss {loss.item():.4f} | "
                f"{sec_per_step:.4f} s/step | "
                f"{total_elapsed/60:.1f} dk"
            )

            last_print_time = now
            last_print_step = step

        if step % EVAL_EVERY == 0 or step == MAX_STEPS:
            now = time.perf_counter()
            elapsed = previous_elapsed + (now - run_start)

            val_loss = evaluate_loss(model, val_loader)
            val_acc, examples = evaluate_exact_match(model, val_rows)

            print("\n" + "-" * 76)
            print(f"DEĞERLENDİRME @ step {step}")
            print(f"  val loss       : {val_loss:.4f}")
            print(f"  val exact-match: {100*val_acc:.2f}%")

            for inp, gold, pred, ok in examples[:3]:
                print("\n ", "✓" if ok else "✗", inp)
                print("    hedef :", gold)
                print("    tahmin:", pred)

            print("-" * 76 + "\n")

            append_log({
                "step": step,
                "train_loss": float(loss.item()),
                "val_loss": val_loss,
                "val_exact_match": val_acc,
                "seconds_per_step": elapsed / max(1, step),
                "elapsed_minutes": elapsed / 60,
            })

            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {
                        "step": step,
                        "model_state": model.state_dict(),
                        "config": asdict(model.cfg),
                        "best_val": best_val,
                    },
                    CKPT_DIR / "best.pt"
                )

        if step in CHECKPOINT_STEPS:
            elapsed = previous_elapsed + (time.perf_counter() - run_start)
            save_checkpoint(model, optimizer, step, best_val, elapsed)

    # Final test
    print("\nFINAL TEST:")
    id_acc, _ = evaluate_exact_match(model, test_id_rows, n=500)
    ood_acc, _ = evaluate_exact_match(model, test_ood_rows, n=500)

    print(f"  TEST-ID exact-match : {100*id_acc:.2f}%")
    print(f"  TEST-OOD exact-match: {100*ood_acc:.2f}%")
    print("\nEĞİTİM TAMAMLANDI.")


if __name__ == "__main__":
    main()
