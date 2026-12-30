"""Day-basket GRU for H&M. The temporal inputs are a projection of the historical
transactions, with at most 24 steps per example and an auxiliary GRU head."""

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from common import SEED, log
from groups import Group, dense
from neural import preprocess


def series_hm(r, p):
    day = r["day"]
    u = r["u"]
    b = r["p"]
    v = r["price"] * 59000
    ch = r["channel"]
    j = np.lexsort((day, b))
    g = Group(b[j])
    first = dense(len(p), g.id, day[j][g.s])
    age = day - first[b]
    last = np.r_[day[j][1:] != day[j][:-1], True]
    last[g.e] = True
    kk = np.flatnonzero(last)
    cnt = np.empty(len(b), dtype=np.int32)
    cnt[j] = np.repeat(kk, np.diff(np.r_[-1, kk])) - np.repeat(g.s, g.cnt) + 1
    # initial selling price per item as reference
    one = day == first[b]
    price = np.zeros(len(p), "float32")
    np.maximum.at(price, b[one], v[one])
    order = np.lexsort((b, day, u))
    u = u[order]
    b = b[order]
    day = day[order]
    v = v[order]
    ch = ch[order]
    s = np.flatnonzero(np.r_[True, (day[1:] != day[:-1]) | (u[1:] != u[:-1])])
    nd = np.diff(np.r_[s, len(day)])

    def mean(a):
        return np.add.reduceat(a, s) / nd

    cat = p["s_index_group_no"].to_numpy("int32")[b]
    idx = p["s_section_no"].to_numpy("int32")[b]
    idx = np.where(idx >= 0, idx % 100, 100)
    K = {}
    K["n"] = np.log(nd)
    K["pr"] = mean(np.log1p(v)) - 7
    K["spend"] = np.log1p(np.add.reduceat(v, s)) - 8
    K["mn"] = np.log1p(np.minimum.reduceat(v, s)) - 7
    K["mx"] = np.log1p(np.maximum.reduceat(v, s)) - 7
    K["age"] = mean(np.log1p(age[order])) / 2 - 1
    K["pop"] = mean(np.log(cnt[order])) / 2 - 2
    K["cat"] = mean(cat) - 1
    K["chan"] = mean(ch)
    K["lastch"] = ch[np.r_[s[1:] - 1, len(day) - 1]]
    K["section"] = idx[s]
    K["holiday"] = np.cos(day[s] / 365.25 * 2 * np.pi)
    K["weekend"] = day[s] % 7 < 2
    K["rep"] = (
        1
        - (
            np.add.reduceat(np.r_[True, b[1:] != b[:-1]], s)
            - np.r_[True, b[s[1:]] != b[s[1:] - 1]]
            + 1
        )
        / nd
    )
    K["discount"] = mean((v / np.maximum(1, price[b])).clip(0, 2)) - 1
    K["odd"] = mean(np.rint(v) % 100 != 99)
    for i in [1, 2, 3, 4, 5]:
        K["cat" + str(i)] = mean(cat == i)
    for i in range(7):
        K["day" + str(i)] = (day[s] % 7) == i
    return pd.DataFrame(K, dtype="float32").assign(u=u[s], day=day[s])


class RNN(nn.Module):
    def __init__(self, ncol, width, p):
        super().__init__()
        self.emb = nn.Embedding(101, 12)
        self.proj = nn.Sequential(nn.Linear(width + 12 + 6, 64), nn.SiLU())
        self.rnn = nn.GRU(64, 96, batch_first=True)
        self.norm = nn.BatchNorm1d(96)
        self.tab = nn.Sequential(
            nn.Linear(ncol, 300),
            nn.BatchNorm1d(300),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(300, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.head = nn.Sequential(
            nn.Linear(192 + 96, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(256, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(192, p),
        )
        self.catout = nn.Linear(96, p)

    def forward(self, x, ix, ages, seq, training=False):
        u, d, f, tag = seq
        l = 24
        j = ix[:, None] - torch.arange(l - 1, -1, -1, device=ix.device)[None, :]
        mask = (j >= 0) & (u[ix][:, None] == u[j])
        j = j.clamp(min=0)
        a = (ages[:, None] - d[j]).float()
        g = (a[:, :-1] - a[:, 1:]).masked_fill(~mask[:, :-1], 0)
        gap = F.pad(g, (1, 0))
        nxt = F.pad(g, (0, 1))
        mass = torch.stack(
            [
                torch.log1p(a.clip(min=0)) * 0.5 - 2,
                torch.log1p(gap),
                torch.log1p(nxt),
                (a == 0).float(),
                (a < 91).float(),
                (a < 7).float(),
            ],
            -1,
        )
        xa = self.proj(torch.cat([f[j].float(), self.emb(tag[j]), mass], dim=2)) * mask.unsqueeze(
            -1
        )
        h, _ = self.rnn(xa.float())
        v = self.norm(h[:, -1])
        z = self.tab(x.float())
        return self.head(torch.cat([v, z], 1)), self.catout(v)


def seqnet(x, q, y, series, xday, qday, weights=None, cb=None, epochs=8, nmodels=3, seed=0):
    torch.set_num_threads(5)
    torch.set_float32_matmul_precision("high")
    N = 6144
    u = series.pop("u").to_numpy()
    d = series.pop("day").to_numpy()
    cat = series.pop("section").to_numpy("int64")
    seq = [torch.as_tensor(z, device="cuda") for z in [u, d, series.values.astype("float16"), cat]]

    def index(df, days):
        ids = df.index.to_numpy(dtype="int64")
        j = np.searchsorted(u.astype("int64") * 10000 + d, ids * 10000 + days, side="right") - 1
        j = np.where((j >= 0) & (u[j] == ids), j, -1)
        return torch.as_tensor(j, device="cuda"), torch.as_tensor(days, device="cuda")

    ind, age = index(x, xday)
    qi, qa = index(q, qday)
    X, Q = preprocess(x, q)
    Y = torch.tensor(y.reshape(len(x), -1), dtype=torch.float32, device="cuda")
    W = torch.tensor(
        weights if weights is not None else np.ones(len(x)), dtype=torch.float32, device="cuda"
    )
    W /= W.mean()
    log("sequence model", x.shape, Y.shape, Q.shape)
    result = []
    for i in range(nmodels):
        torch.manual_seed(seed + i + SEED)
        model = RNN(x.shape[1], series.shape[1], Y.shape[1]).to("cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03, fused=True)
        K = len(x) // N
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            opt, 0.003, total_steps=epochs * K, pct_start=0.1, div_factor=10, final_div_factor=4.0
        )
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(x), device="cuda")
            for k in range(K):
                j = perm[k * N : k * N + N]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out, aux = model(X[j], ind[j], age[j], seq)
                    loss = F.binary_cross_entropy_with_logits(
                        out, Y[j], reduction="none"
                    ) + 0.30 * F.binary_cross_entropy_with_logits(aux, Y[j], reduction="none")
                    loss = (loss * W[j, None]).mean()
                loss.backward()
                opt.step()
                schedule.step()
            if cb or ep == epochs - 1:
                model.eval()
                pred = []
                with torch.no_grad():
                    for l in range(0, len(q), N):
                        p = slice(l, l + N)
                        # keep the inference kernel shape fixed even on the last block
                        k = len(qi[p])
                        pad = N - k
                        pred.append(
                            torch.sigmoid(
                                model(
                                    F.pad(Q[p], (0, 0, 0, pad)),
                                    F.pad(qi[p], (0, pad)),
                                    F.pad(qa[p], (0, pad)),
                                    seq,
                                )[0][:k]
                            )
                        )
                pv = torch.cat(pred).cpu().numpy()
                if cb:
                    cb(ep, pv)
        result.append(pv)
    return np.mean(result, axis=0)
