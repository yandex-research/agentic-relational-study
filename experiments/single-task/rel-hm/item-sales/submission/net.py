"""Small residual feed-forward networks. Batches at inference use frozen stats."""
import torch
from torch import nn
import time


def tt(x, dtype=torch.float):
    return torch.as_tensor(x, dtype=dtype, device='cuda')


def norm(train, valid):
    std, m = torch.std_mean(train[::5], dim=0)
    std = std.clamp_min_(.075)
    for x in (train, valid):
        x.sub_(m).div_(std).clip_(-5, 5)


class ResBlock(nn.Module):
    def __init__(self, width, drop):
        super().__init__()
        self.net = nn.Sequential(nn.BatchNorm1d(width), nn.Linear(width, width * 2),
                                 nn.SiLU(), nn.Dropout(drop), nn.Linear(width * 2, width),
                                 nn.Dropout(drop / 2))

    def forward(self, x):
        return x + self.net(x)


def fit(data, seed, width=128, depth=2, drop=.36, epochs=10, batch=8192):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    model = nn.Sequential(
        nn.Linear(data.a.shape[-1], width),
        *[ResBlock(width, drop) for _ in range(depth)],
        nn.BatchNorm1d(width), nn.SiLU(), nn.Linear(width, data.n_out)
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.02, fused=True)
    nstep = len(data.a) // batch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, .004, epochs=epochs, steps_per_epoch=nstep, pct_start=.1,
        div_factor=10, final_div_factor=10, cycle_momentum=False)
    now = time.monotonic()
    print('Training', data.a.shape, 'epoch length', nstep, flush=True)
    for epoch in range(epochs):
        model.train()
        tot = 0
        for i in torch.randperm(len(data.a), device='cuda')[:batch * nstep].split(batch):
            opt.zero_grad(set_to_none=True)
            pred = model(data.a[i])
            loss = data.loss(pred, i)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
            scheduler.step()
            tot = tot + loss.detach()
        if epoch in (0, epochs // 2, epochs - 1):
            print('epoch', epoch + 1, '%.1fs' % (time.monotonic() - now),
                  'loss %.5f' % (tot.item() / nstep), flush=True)
    model.eval()
    with torch.no_grad():
        z = torch.cat([model(x) for x in data.b.split(4096)]).cpu().numpy()
    return data.predict(z)
