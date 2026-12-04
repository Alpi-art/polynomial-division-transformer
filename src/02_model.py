# -*- coding: utf-8 -*-
"""
Polynomial Long Division
02_model.py

İlk model:
- Decoder-only Transformer
- 2 katman
- 4 attention head
- d_model = 128
- MLP = 512
- dropout = 0
- Yaklaşık 0.4 milyon parametre

Bu dosya:
1) Matematik tokenizer'ını tanımlar.
2) Küçük Transformer'ı tanımlar.
3) Hidden state, attention ve MLP çıktılarını daha sonra inceleyebilmemiz
   için cache döndürebilir.
4) Çalıştırıldığında modelin parametre sayısını ve basit forward testini yapar.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1) TOKENIZER
# ============================================================

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<ANS>"]

# DIV, Q ve R tek token.
# Sayılar ise basamak basamak tokenlanır; böylece eğitimde görülmeyen 17, 26, 104
# gibi sayıları da 1-7, 2-6, 1-0-4 olarak ifade edebiliriz.
MATH_TOKENS = [
    "DIV", "Q", "R", "x",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "+", "-", "*", "^", "(", ")", ",", "=", ";"
]

VOCAB = SPECIAL_TOKENS + MATH_TOKENS
STOI = {tok: i for i, tok in enumerate(VOCAB)}
ITOS = {i: tok for tok, i in STOI.items()}

PAD_ID = STOI["<PAD>"]
BOS_ID = STOI["<BOS>"]
EOS_ID = STOI["<EOS>"]
ANS_ID = STOI["<ANS>"]

# Uzun anahtar önce yakalansın.
_TOKEN_RE = re.compile(r"DIV|Q|R|x|\d|[+\-*^(),=;]")


def tokenize(text: str) -> List[str]:
    """
    Örnek:
      DIV(-5*x^2-26*x-8,x+5)
    ->
      ['DIV','(','-','5','*','x','^','2','-', ...]
    """
    compact = text.replace(" ", "")
    tokens = _TOKEN_RE.findall(compact)

    reconstructed = "".join(tokens)
    if reconstructed != compact:
        raise ValueError(
            f"Tokenizer tüm metni okuyamadı.\n"
            f"Girdi       : {compact}\n"
            f"Okunabilen  : {reconstructed}"
        )
    return tokens


def encode(text: str) -> List[int]:
    return [STOI[t] for t in tokenize(text)]


def decode(ids: List[int]) -> str:
    """
    Özel tokenlar hariç metni geri kurar.
    """
    out = []
    for idx in ids:
        tok = ITOS[int(idx)]
        if tok in ("<PAD>", "<BOS>", "<EOS>", "<ANS>"):
            continue
        out.append(tok)
    return "".join(out)


def make_sequence(input_text: str, target_text: str) -> List[int]:
    """
    Decoder-only eğitim dizisi:

      <BOS> SORU <ANS> CEVAP <EOS>
    """
    return (
        [BOS_ID]
        + encode(input_text)
        + [ANS_ID]
        + encode(target_text)
        + [EOS_ID]
    )


# ============================================================
# 2) MODEL AYARLARI
# ============================================================

@dataclass
class ModelConfig:
    vocab_size: int = len(VOCAB)
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_mlp: int = 512
    max_seq_len: int = 128
    dropout: float = 0.0


# ============================================================
# 3) TRANSFORMER BLOĞU
# ============================================================

class TransformerBlock(nn.Module):
    """
    Pre-LN Transformer bloğu:

        x
        │
        ├─ LayerNorm → Multi-Head Attention → + residual
        │
        └─ LayerNorm → MLP                 → + residual

    cache_activations=True olduğunda daha sonra mekanistik analiz için:
    - attention çıktısı
    - attention ağırlıkları
    - MLP çıktısı
    - blok çıkışı

    saklanabilir.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()

        self.ln1 = nn.LayerNorm(cfg.d_model)

        self.attn = nn.MultiheadAttention(
            embed_dim=cfg.d_model,
            num_heads=cfg.n_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )

        self.ln2 = nn.LayerNorm(cfg.d_model)

        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_mlp),
            nn.GELU(),
            nn.Linear(cfg.d_mlp, cfg.d_model),
        )

        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        cache_activations: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:

        # ----- Attention
        a_in = self.ln1(x)

        attn_out, attn_weights = self.attn(
            a_in,
            a_in,
            a_in,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=cache_activations,
            average_attn_weights=False,
        )

        x = x + self.dropout(attn_out)

        # ----- MLP
        m_in = self.ln2(x)
        mlp_out = self.mlp(m_in)
        x = x + self.dropout(mlp_out)

        cache = None
        if cache_activations:
            cache = {
                "attn_out": attn_out.detach(),
                "attn_weights": attn_weights.detach(),
                "mlp_out": mlp_out.detach(),
                "resid_post": x.detach(),
            }

        return x, cache


# ============================================================
# 4) TINY TRANSFORMER
# ============================================================

class TinyPolyTransformer(nn.Module):

    def __init__(self, cfg: Optional[ModelConfig] = None):
        super().__init__()

        self.cfg = cfg or ModelConfig()

        self.token_embedding = nn.Embedding(
            self.cfg.vocab_size,
            self.cfg.d_model,
            padding_idx=PAD_ID,
        )

        # Öğrenilebilir positional embedding.
        self.position_embedding = nn.Embedding(
            self.cfg.max_seq_len,
            self.cfg.d_model,
        )

        self.blocks = nn.ModuleList(
            [TransformerBlock(self.cfg) for _ in range(self.cfg.n_layers)]
        )

        self.ln_final = nn.LayerNorm(self.cfg.d_model)
        self.lm_head = nn.Linear(
            self.cfg.d_model,
            self.cfg.vocab_size,
            bias=False,
        )

        # Embedding ve output ağırlığını paylaş.
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _causal_mask(self, seq_len: int, device: torch.device):
        """
        Token yalnız kendisini ve solundaki tokenları görebilir.
        Gelecekteki cevap tokenlarına bakamaz.
        """
        return torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                device=device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_activations: bool = False,
    ):
        """
        input_ids: [batch, seq]

        Dönüş:
        - logits: [batch, seq, vocab]
        - cache: mekanistik analiz için katman aktivasyonları
        """
        batch_size, seq_len = input_ids.shape

        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Dizi çok uzun: {seq_len}. "
                f"Model max_seq_len={self.cfg.max_seq_len}"
            )

        positions = torch.arange(
            seq_len,
            device=input_ids.device,
        ).unsqueeze(0)

        x = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions)
        )

        key_padding_mask = input_ids.eq(PAD_ID)
        causal_mask = self._causal_mask(seq_len, input_ids.device)

        caches = []

        for block in self.blocks:
            x, block_cache = block(
                x,
                causal_mask=causal_mask,
                key_padding_mask=key_padding_mask,
                cache_activations=cache_activations,
            )

            if cache_activations:
                caches.append(block_cache)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        return logits, caches


# ============================================================
# 5) PARAMETRE SAYISI
# ============================================================

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================
# 6) KENDİ KENDİNE TEST
# ============================================================

def main():
    print("=" * 72)
    print("TINY TRANSFORMER — MODEL TESTİ")
    print("=" * 72)

    cfg = ModelConfig()
    model = TinyPolyTransformer(cfg)

    n_params = count_parameters(model)

    print("\nMODEL:")
    print(f"  Katman sayısı : {cfg.n_layers}")
    print(f"  Attention head : {cfg.n_heads}")
    print(f"  d_model        : {cfg.d_model}")
    print(f"  MLP boyutu     : {cfg.d_mlp}")
    print(f"  Max sequence   : {cfg.max_seq_len}")
    print(f"  Dropout        : {cfg.dropout}")
    print(f"  Vocabulary     : {cfg.vocab_size}")
    print(f"  Parametre      : {n_params:,}")

    example_input = "DIV(-5*x^2-26*x-8,x+5)"
    example_target = "Q=-5*x-1;R=-3"

    print("\nTOKENIZER TESTİ:")
    print("  Soru :", example_input)
    print("  Token:", tokenize(example_input))
    print("  ID   :", encode(example_input))

    seq = make_sequence(example_input, example_target)

    print("\nTAM EĞİTİM DİZİSİ:")
    print(" ", [ITOS[i] for i in seq])

    input_ids = torch.tensor([seq], dtype=torch.long)

    with torch.no_grad():
        logits, caches = model(
            input_ids,
            cache_activations=True,
        )

    print("\nFORWARD TESTİ:")
    print("  input shape :", tuple(input_ids.shape))
    print("  logits shape:", tuple(logits.shape))
    print("  cache katman:", len(caches))
    print(
        "  attention shape:",
        tuple(caches[0]["attn_weights"].shape),
    )
    print(
        "  hidden-state shape:",
        tuple(caches[0]["resid_post"].shape),
    )

    print("\nMODEL ÇALIŞIYOR.")
    print("Henüz hiçbir şey öğrenmedi; ağırlıklar rastgele.")


if __name__ == "__main__":
    main()
