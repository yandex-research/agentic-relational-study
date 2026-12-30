"""A nonlinear intensity model for upvotes with negative binomial noise."""
from dense import Dense, encode
from common import *
import torch
from scipy.stats import nbinom


def rate(x, feature):

    def f(k):
        return x[:, feature.index(k)]
    # Smooth pace and a burst of attention at creation.
    return .012 + .1 / np.sqrt(1 + f('age')) + .27 * f('upExp200') * 91 / 200 + .1 * f('up91') + .095 * f('up365') + .086 * f('allupExp240')


def fit(x, y, z, wt, feature, kind, rs, offset=True):
    epochs = 8
    bs = 4096
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(seed + rs)
    a, b = encode(x, z, kind)
    model = Dense(a.shape[1], 2, mid=384, drop=.24).cuda()
    target = torch.as_tensor(y, device='cuda').view(-1)
    weight = torch.as_tensor(wt, device='cuda')
    v = torch.as_tensor(rate(x, feature), device='cuda')
    u = torch.as_tensor(rate(z, feature), device='cuda')
    if not offset:
        v[:] = .05
        u[:] = .05
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.03, fused=True)
    num = len(x) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.002, epochs=epochs, steps_per_epoch=num,
        pct_start=.15, div_factor=8, final_div_factor=10)

    def param(a, c):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(a).float()
        mu = out[:, 0].clamp(-5, 7).exp() * c
        k = (out[:, 1] + 1.).clamp(-3, 4).exp()
        return mu, k
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x), device='cuda')
        for j in range(num):
            i = perm[j * bs:(j + 1) * bs]
            opt.zero_grad(set_to_none=True)
            mu, k = param(a[i], v[i])
            yy = target[i]
            ln = -torch.lgamma(yy + k) + torch.lgamma(k) + k * torch.log1p(mu / k) + yy * torch.log1p(k / mu)
            loss = (ln * weight[i]).mean()
            loss.backward()
            opt.step()
            sch.step()
    model.eval()
    with torch.no_grad():
        mu, k = param(b, u)
        k = k.cpu().numpy()[:, None]
        mu = mu.cpu().numpy()[:, None]
        return nbinom.sf(np.arange(15), k, k / (k + mu))


def nb(x, y, z, wt, feature):
    ps = []
    for i, kind in enumerate(['rank', 'normal', 'normal', 'rank']):
        ps.append(fit(x, y, z, wt, feature, kind, i, i != 2))
        log('vote density', i)
    torch.cuda.empty_cache()
    return np.mean(ps, axis=0)
