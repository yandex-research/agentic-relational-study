"""Minimal inference-only WordPiece + BERT with mean pooling."""

import functools
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

PATH = Path(__file__).parent / "pubmed"


def encode(docs, limit):
    voc = {w: j for j, w in enumerate((PATH / "vocab.txt").read_text().splitlines())}

    @functools.lru_cache(maxsize=180000)
    def pieces(word):
        if word in voc:
            return (voc[word],)
        n = len(word)
        i = 0
        ws = []
        if n > 80:
            return (1,)
        while i < n:
            for k in range(min(n, i + 18), i, -1):
                s = ("##" if i else "") + word[i:k]
                if s in voc:
                    ws.append(voc[s])
                    i = k
                    break
            else:
                return (1,)
        return tuple(ws)

    pat = re.compile(r"[^\W_]+|[^\s\w]|_")
    x = np.zeros((len(docs), limit), dtype=np.int32)
    for j, d in enumerate(docs):
        ids = [voc["[CLS]"]]
        for w in pat.finditer(d.lower()):
            ids.extend(pieces(w.group()))
            if len(ids) >= limit - 1:
                break
        ids = ids[: limit - 1] + [voc["[SEP]"]]
        x[j, : len(ids)] = ids
    return x


@torch.inference_mode()
def embed(docs, limit=144):
    ids = encode(docs, limit)
    weights = load_file(str(PATH / "model.safetensors"), device="cuda:0")

    def norm(x, k):
        return F.layer_norm(x, (768,), weights[k + ".weight"], weights[k + ".bias"], eps=1e-12)

    def dense(x, k):
        return F.linear(x, weights[k + ".weight"], weights[k + ".bias"])

    def run(x):
        bs, L = x.shape
        mask = x != 0
        h = (
            weights["embeddings.word_embeddings.weight"][x]
            + weights["embeddings.position_embeddings.weight"][:L]
            + weights["embeddings.token_type_embeddings.weight"][0]
        )
        h = norm(h, "embeddings.LayerNorm")
        for j in range(12):
            root = f"encoder.layer.{j}."
            q, k, v = [
                dense(h, root + "attention.self." + p).view(bs, L, 12, 64).transpose(1, 2)
                for p in ["query", "key", "value"]
            ]
            att = (
                F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
                .transpose(1, 2)
                .reshape(bs, L, 768)
            )
            h = norm(
                h + dense(att, root + "attention.output.dense"), root + "attention.output.LayerNorm"
            )
            h = norm(
                h + dense(F.gelu(dense(h, root + "intermediate.dense")), root + "output.dense"),
                root + "output.LayerNorm",
            )
        return F.normalize((mask.unsqueeze(-1) * h.float()).sum(1)).cpu().numpy()

    lengths = (ids != 0).sum(1)
    ix = lengths.argsort()
    res = np.empty((len(ix), 768), dtype=np.float32)
    for b in range(0, len(ix), 256):
        sl = ix[b : b + 256]
        length = int((max(lengths[sl]) + 7) // 8 * 8)
        res[sl] = run(torch.as_tensor(ids[sl, :length], device="cuda"))
    assert np.isfinite(res).all()
    weights.clear()
    torch.cuda.empty_cache()
    return res
