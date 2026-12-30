"""Small offline implementation of the PubMedBERT encoder for trial narratives."""

import functools
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).with_name("biomed")


class Tokenizer:
    def __init__(self):
        self.v = {k: i for i, k in enumerate((ROOT / "vocab.txt").read_text().splitlines())}
        self.r = re.compile(r"[^\W_]+|[^\s\w]|_")

    @functools.lru_cache(maxsize=280000)
    def tok(self, s):
        if s in self.v:
            return [self.v[s]]
        if len(s) > 100:
            return [1]
        if not s.isascii():
            s = "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))
        i = 0
        out = []
        while i < len(s):
            end = len(s)
            while end > i:
                sub = ("##" if i else "") + s[i:end]
                if sub in self.v:
                    break
                end -= 1
            if end == i:
                return [1]
            out.append(self.v[sub])
            i = end
        return out

    def encode(self, texts, maxlen=224):
        x = np.zeros((len(texts), maxlen), np.int32)
        for i, s in enumerate(texts):
            ids = [2]
            for k in self.r.findall(s[: maxlen * 10].lower()):
                ids.extend(self.tok(k))
                if len(ids) >= maxlen - 1:
                    break
            ids = ids[: maxlen - 1] + [3]
            x[i, : len(ids)] = ids
        return x


class Block(nn.Module):
    def __init__(self, w, p, dropout=0.0):
        super().__init__()

        def get(a, b):
            return torch.cat([w[p + k + "." + b] for k in a]) if isinstance(a, list) else w[p + a + "." + b]

        def layer(a, ln=False):
            wt = get(a, "weight")
            b = get(a, "bias")
            lay = nn.LayerNorm(768, eps=1e-12) if ln else nn.Linear(wt.shape[1], wt.shape[0])
            lay.weight = nn.Parameter(wt)
            lay.bias = nn.Parameter(b)
            return lay

        self.qkv = layer(["attention.self." + k for k in ["query", "key", "value"]])
        self.proj = layer("attention.output.dense")
        self.n1 = layer("attention.output.LayerNorm", True)
        self.fc = layer("intermediate.dense")
        self.fc2 = layer("output.dense")
        self.n2 = layer("output.LayerNorm", True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        b, n, _ = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = self.n1(x + self.dropout(self.proj(a.transpose(1, 2).reshape(b, n, 768))))
        return self.n2(x + self.dropout(self.fc2(F.gelu(self.fc(x)))))


class Encoder(nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        w = load_file(ROOT / "weights.safetensors")
        self.word = nn.Embedding.from_pretrained(w["embeddings.word_embeddings.weight"])
        self.pos = nn.Parameter(
            w["embeddings.position_embeddings.weight"] + w["embeddings.token_type_embeddings.weight"][0]
        )
        self.norm = nn.LayerNorm(768, eps=1e-12)
        self.norm.weight = nn.Parameter(w["embeddings.LayerNorm.weight"])
        self.norm.bias = nn.Parameter(w["embeddings.LayerNorm.bias"])
        self.layers = nn.ModuleList([Block(w, "encoder.layer." + str(i) + ".", dropout) for i in range(12)])

    def forward(self, ids):
        mask = ids != 0
        x = self.norm(self.word(ids) + self.pos[: ids.shape[1]])
        for layer in self.layers:
            x = layer(x, mask[:, None, None, :])
        x = x.float()
        return (x * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)


@torch.inference_mode()
def embed(model, tok, batch=192):
    ll = np.count_nonzero(tok, 1)
    ordr = np.argsort(ll, kind="stable")
    out = np.empty((len(tok), 768), "f")
    for i in range(0, len(tok), batch):
        idx = ordr[i : i + batch]
        width = (ll[idx[-1]] + 15) // 16 * 16
        ids = torch.tensor(tok[idx, :width], device="cuda", dtype=torch.long)
        out[idx] = F.normalize(model(ids), dim=1).cpu().numpy()
    return out
