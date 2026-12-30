"""Experimental weekly sales model with a channel-wise temporal CNN."""

import numpy as np
import torch
import torch.nn.functional as F
from common import SEED, log
from scipy.special import expit
from tensor import clean, encode
from torch import nn


class SalesNet(nn.Module):
    def __init__(self, width, bins, numchannels, hidden=64):
        super().__init__()
        self.channels = numchannels
        ds = []
        c = numchannels + 5
        for k, size in enumerate([3, 5, 7]):
            ds.append(
                nn.Sequential(
                    nn.Conv1d(c, hidden, kernel_size=size, padding="same", bias=False),
                    nn.BatchNorm1d(hidden),
                    nn.SiLU(),
                    nn.Dropout(0.10),
                )
            )
            c = hidden
        self.conv = nn.ModuleList(ds)
        self.pool = nn.Linear(8 * hidden, 192)
        self.tab = nn.Sequential(
            nn.Dropout(0.01),
            nn.Linear(width, 384, bias=False),
            nn.BatchNorm1d(384),
            nn.SiLU(),
            nn.Dropout(0.22),
        )
        self.pooled = nn.Sequential(nn.BatchNorm1d(192), nn.SiLU(), nn.Dropout(0.18))
        self.head = nn.Sequential(
            nn.Linear(576, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.24),
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.17),
            nn.Linear(128, bins + 4),
        )

    def forward(self, x, s):
        h = s.transpose(1, 2)
        for k, conv in enumerate(self.conv):
            new = conv(h)
            h = new if k == 0 else new + h
        ready = torch.cat(
            [
                h[:, :, 0],
                h[:, :, 1],
                h[:, :, :3].mean(2),
                h[:, :, :7].mean(2),
                h[:, :, 7:14].mean(2),
                h[:, :, 14:28].mean(2),
                h[:, :, 28:].mean(2),
                h.max(2).values,
            ],
            1,
        )
        f = self.pooled(self.pool(ready))
        return self.head(torch.cat([f, self.tab(x)], 1)).float()


def sales_cnn(db, x, y, z, names, days, retail, ev, seed=30, epochs=11, relative=False):
    torch.manual_seed(seed + SEED)

    def get(x, k):
        return x[:, names.index(k)]

    px = get(x, "pbase").clip(4)
    pz = get(z, "pbase").clip(4)
    bx = np.log(0.62 + get(x, "adj"))
    bz = np.log(0.62 + get(z, "adj"))
    ly = np.log(y / px + 0.62)
    binary = (y > 0).astype("f")
    weight = ((px / 130) ** 0.45 * np.exp(bx * 0.24)).clip(0.25, 5) * np.minimum(1, 1.26 - days / 580)
    weight /= weight.mean()
    bins = np.log(
        np.array(
            [
                0.5,
                1.5,
                2.5,
                3.5,
                4.5,
                5.5,
                6.5,
                7.5,
                8.5,
                10,
                12,
                15,
                18,
                22,
                27,
                33,
                40,
                50,
                62,
                75,
                90,
                110,
                135,
                165,
                200,
                250,
                300,
                370,
                450,
                560,
                680,
                850,
                1050,
                1300,
                1600,
            ]
        )
        + 0.62
    )
    tb = clean(bins)
    n = retail.n
    end = retail.days - 1
    code = torch.as_tensor(
        np.concatenate(
            [get(x, "a").astype(int) + n * (end - days.astype(int)), get(z, "a").astype(int) + n * end]
        ).astype(np.int32),
        device="cuda",
    )

    def mat(v):
        return clean(v).flatten()

    q = mat(retail.q)
    pr = mat(retail.s) / q.clamp(min=1)
    on = mat(retail.o)
    sale = mat(retail.daily["regular"]) / q.clamp(min=1)
    priceon = mat(retail.daily["onlineamt"]) / on.clamp(min=1)
    priceoff = (mat(retail.s) - mat(retail.daily["onlineamt"])) / (q - on).clamp(min=1)
    scale = (q > 0).float()
    dow = (torch.arange(end + 1, device="cuda") % 7)[:, None].expand(-1, n).flatten().float()
    m = mat(retail.normqty)
    web = mat(retail.normon)
    feats = [
        q.log1p(),
        on.log1p(),
        (q - on).log1p(),
        on / q.clamp(min=1),
        scale,
        pr.log1p() * 0.3,
        m.log1p(),
        web.log1p(),
        sale,
        torch.cos(dow * 0.8976),
        torch.sin(dow * 0.8976),
        (dow <= 1).float(),
    ]
    for key in ["repeat", "age", "basket", "club", "unique"]:
        f = mat(retail.daily[key]) / q.clamp(min=1)
        if key == "age":
            f = (f - 35) * scale / 15
        feats.append(f)
    norm = [mat(retail.hi), pr, priceon, priceoff, q]
    channels = len(feats)
    g = torch.stack(feats + norm, 1).half()
    del feats, norm
    ref = clean(np.column_stack([np.r_[px, pz], np.r_[bx, bz]]))
    offset = torch.arange(42, device="cuda", dtype=torch.int32) * n

    def series(idx):
        c = code[idx, None] - offset
        v = g[c.clip(min=0)].float()
        v[c < 0] = 0
        px = ref[idx, 0]
        bx = ref[idx, 1]
        v[:, :, channels : channels + 4] = (v[:, :, channels : channels + 4] / px[:, None, None]).clip(0, 2.4)
        v[:, :, -1] = (v[:, :, -1] * 6 / (1 + bx.exp()[:, None])).log1p()
        return v

    cols = [
        j
        for j, k in enumerate(names)
        if not k.startswith(("grp_", "pay", "prodage"))
        or k.startswith(("grp_style", "grp_brand", "grp_kind"))
    ]
    a, b = encode(x[:, cols], z[:, cols], seed=seed, mode="rank" if relative else "both")
    if relative:
        # Learn category share using a smoothed historical weekly floor for total demand.
        vol = retail.q.sum(1)
        ss = np.array(
            [
                (vol[max(0, t - 20) : t + 1].mean() * 7 / max(1.0, vol[t + 1 : t + 8].sum()))
                for t in range(end - 6)
            ]
        )
        ly = np.log(y * ss[end - days.astype(int)] / px + 0.62)
    label = clean(np.column_stack([ly, weight, binary, bx]))

    def loss(p, label):
        y, w, has, off = label.unbind(dim=1)
        m = p[:, 0] + off
        med = p[:, 1] + off
        hit = F.binary_cross_entropy_with_logits(p[:, 2] + 1.7 * off - 0.75, has, reduction="none")
        s = F.smooth_l1_loss(med, y, beta=0.07, reduction="none")
        l = (m[:, None] - tb) / (0.13 + 0.62 * p[:, 3:4].sigmoid()) + p[:, 4:]
        ord = F.binary_cross_entropy_with_logits(l, (y[:, None] > tb).float(), reduction="none").mean(1)
        return (w * ((m - y) ** 2 + 0.8 * s + 0.23 * hit + 1.5 * ord)).mean()

    batch = 4096
    steps = len(x) // batch
    net = SalesNet(a.shape[1], len(bins), channels).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0036, weight_decay=0.012, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        0.0036,
        total_steps=epochs * steps,
        pct_start=0.1,
        div_factor=8.0,
        final_div_factor=4.0,
        cycle_momentum=False,
    )

    def decode(p):
        m = p[:, 0] + bz
        med = p[:, 1] + bz
        nz = expit(p[:, 2] + 1.7 * bz - 0.75)
        mix = 0.4 * m + 0.6 * med
        amt = np.where(nz > 0.5, np.maximum(np.exp(mix) - 0.62, 0.65), 0) * pz
        return amt

    log("training CNN")
    ps = []
    for ep in range(epochs):
        net.train()
        indices = torch.randperm(len(x), device="cuda")[: steps * batch].view(steps, batch)
        for k, idx in enumerate(indices.unbind()):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = net(a[idx].float(), series(idx))
            ll = loss(p, label[idx])
            ll.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, foreach=True)
            opt.step()
            sched.step()
        if ep + 1 in [3, 5, 7, 9, epochs]:
            net.eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                p = (
                    torch.cat(
                        [
                            net(b[idx].float(), series(idx + len(x)))
                            for idx in torch.arange(len(b), device="cuda").split(4096)
                        ]
                    )
                    .cpu()
                    .numpy()
                )
            ev(decode(p), str(ep + 1))
            ps.append(p)
    return decode(np.mean(ps[-3:], 0))
