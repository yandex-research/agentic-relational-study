"""Basket set encoder and causal purchase-history network."""
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline import progress


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32 = True


class BasketGRU(nn.Module):
    def __init__(self, x, baskets, channels, *, width=128, drop=.28, rank=False):
        super().__init__()
        self.channels = channels
        self.rank = rank
        dim = 48 if rank else 32
        inner = 128 if rank else 96
        # All product metadata fields index disjoint parts of one vocabulary.
        self.emb = nn.Embedding(baskets.ncat, 8)
        n = baskets.x.shape[1] + 8*baskets.cats.shape[1]
        self.article = nn.Sequential(nn.Linear(n, inner), nn.SiLU(), nn.Dropout(.1),
                                     nn.Linear(inner, dim), nn.SiLU())
        self.base = nn.Sequential(nn.Linear(x.shape[1]+dim+8, width), nn.LayerNorm(width),
                                  nn.SiLU(), nn.Dropout(drop))
        self.gru = nn.GRU(width, width, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2*width, width), nn.LayerNorm(width),
                                  nn.SiLU(), nn.Dropout(drop))
        self.out = nn.Linear(width, 13 * channels)
        if rank:
            self.rep = nn.Sequential(nn.Linear(dim+32, 64), nn.SiLU(), nn.Dropout(.1),
                                     nn.Linear(64, 2))
            self.context = nn.Linear(width, 32)
        self.register_buffer('weekday', torch.eye(8)*2.5)
        # Initialize with decreasing baseline hazards and lower reorder rates.
        base = -3.85 - .35 * torch.log(torch.arange(1., 14)[:, None])
        mark = torch.tensor([0., 0., -1.6, -1.2] + [-.5]*(channels-4))
        self.register_buffer('prior', base + mark)
        self.week = nn.Parameter(torch.zeros(7, 13, channels))

    def forward(self, x, baskets, obj, seq, inference=False):
        batch, steps = seq.shape
        loc = torch.where(seq.flatten() >= 0)[0]
        idx = seq.flatten()[loc]
        dw = obj.dw[idx]
        # Encode each purchased article. The masked mean is invariant to
        # permutations of the items within the encoded basket.
        feat, cat, mask, n, p = baskets.get(idx)
        item = self.article(torch.cat([feat.float(), self.emb(cat).flatten(-2)], -1))
        pool = (item * mask[:, :, None]).float().sum(1) / n[:, None]
        inp = self.base(torch.cat([x[idx], self.weekday[dw], pool], dim=1))
        padded = inp.new_zeros((batch*steps, inp.shape[1])).index_copy_(0, loc, inp)
        state, _ = self.gru(padded.reshape(batch, steps, -1))
        state = state.flatten(0, 1)[loc]
        if inference:
            last = (seq >= 0).sum(1).cumsum(0)-1
            inp, state, idx, dw = inp[last], state[last], idx[last], dw[last]
            if self.rank:
                item, mask, n = item[last], mask[last], n[last]
        # Skip from the current basket: keep the impulse of the latest order
        # separate from long-run purchasing propensity.
        h = self.head(torch.cat([state, inp], -1))
        logits = self.out(h).float().view(-1, 13, self.channels) + self.week[dw] + self.prior
        aux = None
        if self.rank:
            # Decompose the reorder logits into contributions of individual
            # products, supervising them with observed within-basket matches.
            ctx = self.context(h)[:, None].expand(-1, item.shape[1], -1)
            scores = self.rep(torch.cat([item, ctx], -1)).float()
            scores = scores.masked_fill(~mask[:, :, None], -50.)
            adj = torch.logsumexp(scores, dim=1) - n.float().log()[:, None]
            logits = logits + F.pad(adj[:, None], (2, self.channels-4))
            if not inference:
                match = baskets.match[p] * mask
                which = (obj.cause[idx] % 2)[:, None, None].expand(-1, p.shape[1], 1)
                score = scores.gather(2, which).squeeze(-1)
                aux = -(F.log_softmax(score, dim=1)*match).sum(1)/match.sum(1).clamp(min=1.)
        return logits, idx, loc, aux


@torch.no_grad()
def predict(model, x, baskets, obj, blocks):
    model.eval()
    pred = []
    for batch in blocks.split(1280):
        logits, idx, _, _ = model(x, baskets, obj, batch, inference=True)
        pred.append(obj.predict(logits, idx))
    return torch.cat(pred)


def fit(x, baskets, obj, blocks, seed, *, epochs=7, lr=.003, bs=1280, **model_params):
    seed_all(seed)
    model = BasketGRU(x, baskets, obj.channels, **model_params).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.025, fused=True)
    steps = len(blocks.train)//bs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, total_steps=epochs*steps, pct_start=.1, div_factor=8.,
        final_div_factor=8., cycle_momentum=False)
    forecasts = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(blocks.train), device='cuda')
        running = torch.zeros((), device='cuda')
        for ix in perm[:steps*bs].view(-1, bs):
            batch = blocks.train[ix]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                y, idx, pos, aux = model(x, baskets, obj, batch[:, :-1])
            # Ignore context-only positions and the first few days with
            # almost no observable customer history.
            warmup = batch[pos//blocks.length, -1] * (blocks.length//2)
            use = (pos % blocks.length >= warmup) & (obj.day[idx] >= 7)
            loss = obj.loss(y[use], idx[use])
            if aux is not None:
                loss = loss + .6*aux[use].mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            sched.step()
            running += loss.detach()
        # Checkpoint averaging, without looking at validation scores.
        if epoch >= epochs-4:
            forecasts.append(predict(model, x, baskets, obj, blocks.infer))
        progress(' epoch', epoch+1, 'training objective %.6f' % (running.item()/steps))
    out = torch.stack(forecasts).mean(0).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError('Non-finite probability')
    return out
