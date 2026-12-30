"""Labels for multi-task training and training loop for the neural networks."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from features import as_np, key
from neural import MLP


def labels(u, t, db, kind='joint'):
    """For training snapshots only. Zero weight if a horizon is censored."""
    evt = key(as_np(db.events, 'u'), as_np(db.events, 't'))
    start = np.searchsorted(evt, key(u, t), 'right')
    assert np.all(t + 91 <= db.cutoff)
    ys, ws = [], []

    def outcome(l, r, w):
        lo = start if l == 0 else np.searchsorted(evt, key(u, t + l), 'right')
        hi = np.searchsorted(evt, key(u, t + r), 'right')
        observed = t + r <= db.cutoff
        ys.append((hi > lo) & observed)
        ws.append(w * observed)

    # Output 0 is the actual task. Predicting shorter and longer-term
    # participation is a way to share information across timescales.
    outcome(0, 91, 1.)
    if kind in ['joint', 'time']:
        for r, w in [(7, .5), (30, .5), (180, .35), (365, .35), (730, .2), (1460, .1)]:
            outcome(0, r, w)
    if kind in ['joint', 'windows']:
        for l, r, w in [(7, 91, .5), (30, 180, .5), (91, 182, .6), (182, 365, .5), (365, 730, .3), (730, 1460, .2)]:
            outcome(l, r, w)
    if kind in ['joint', 'type']:
        k = as_np(db.events, 'kind')
        other = as_np(db.events, 'asker') != as_np(db.events, 'u')
        for m in [k == 1, k == 2, k == 4, ((k == 4) & other) | (k == 2)]:
            ev = evt[m]
            lo = np.searchsorted(ev, key(u, t), 'right')
            hi = np.searchsorted(ev, key(u, t + 91), 'right')
            ys.append(hi > lo)
            ws.append(.4 * (t + 91 <= db.cutoff))
    return np.stack(ys, axis=1).astype('float32'), np.stack(ws, axis=1).astype('float32')


@torch.no_grad()
def predict(net, X):
    net.eval()  # fixed, training-derived batch norm statistics
    scores = []
    for batch in X.split(4096):
        n = len(batch)
        if n < 4096:
            batch = F.pad(batch, (0, 0, 0, 4096 - n))
        scores.append(net(batch)[:n, 0])
    return torch.cat(scores).cpu().numpy()


def fit(X, targets, V, seed=0, epochs=11, lr=.002, bs=4096, weight_decay=.1,
        hidden=(256, 128, 64), drop=.3, dropin=.1, bn=True):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    y, w = [torch.as_tensor(z, device=X.device, dtype=torch.float32) for z in targets]
    w = w / w.mean()
    model = MLP(X.shape[1], hidden, drop, dropin, bn)
    model.net[-1] = nn.Linear(hidden[-1], y.size(1))
    nn.init.constant_(model.net[-1].bias, -2.)
    net = model.net.to(X.device)
    optim = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay, fused=True)
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(X), device=X.device).split(bs):
            if len(idx) == 1:
                continue
            logits = net(X.index_select(0, idx))
            loss = F.binary_cross_entropy_with_logits(logits, y[idx], weight=w[idx])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        yield predict(net, V)
