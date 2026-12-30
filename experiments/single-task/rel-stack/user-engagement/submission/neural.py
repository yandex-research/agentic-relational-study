"""Small regularized neural classifiers for the as-of features."""
import numpy as np
import torch
from torch import nn


def transform(a, b, names, device='cuda', agefill='far', scale=.5):
    # Fit the transformation on training observations only. Use log units
    # for long-tailed activity features and an explicit representation of
    # an unobserved event type in age features.
    is_age = [i for i, n in enumerate(names) if (n.endswith(('_ago', '_first', '_age', '_lag1', '_day2', '_day3', '_day5', '_day11')) or '_back' in n or
                (n.startswith('b_') and not n.endswith(('_delay', '_has', '_n'))))]
    if agefill == 'age':
        is_age = [i for i in is_age if not names[i].startswith(('txt_', 'int_', 'reg_', 'ex_'))]
    delays = [i for i, n in enumerate(names) if n.startswith('b_') and n.endswith('_delay')]
    tiny = [i for i, n in enumerate(names) if n in ('reg_gap', 'reg_net_first', 'evt_span', 'evt_gap_initial', 'evt_gap_last', 'evt_last_run1')]
    bounded = [i for i, n in enumerate(names) if n.endswith(('_frac', '_sin', '_cos', '_hour', '_lt'))]
    def tr(X):
        Y = X.clone()
        Y[:, delays] = torch.where(Y[:, delays] < -9998, 0., Y[:, delays])
        if agefill in ['far', 'age']:
            v = Y[:, is_age]
            Y[:, is_age] = torch.where(v < 0, 3000., v)
        Y[:, tiny] *= 100
        T = torch.sign(Y) * torch.log1p(torch.abs(Y) / scale)
        T[:, bounded] = Y[:, bounded].clamp(-1, 1)
        return T
    def prep(source):
        data = torch.empty(source.shape, dtype=torch.float32, device=device)
        for start in range(0, len(source), 200000):
            v = source[start:start + 200000]
            data[start:start + len(v)] = tr(torch.as_tensor(np.ascontiguousarray(v), device=device))
        return data
    A = prep(a)
    B = prep(b)
    std, mean = torch.std_mean(A, dim=0)
    std = std.clamp_min(.08)
    for arr in (A, B):
        arr.sub_(mean).div_(std).clamp_(-6, 6)
    return A, B


class MLP(nn.Module):
    def __init__(self, nin, hidden=(256, 128, 64), drop=.4, dropin=.1, bn=False):
        super().__init__()
        layers = [nn.Dropout(dropin)]
        for nh in hidden:
            layers.append(nn.Linear(nin, nh))
            if bn:
                layers.append(nn.BatchNorm1d(nh))
            layers.extend([nn.SiLU(), nn.Dropout(drop)])
            nin = nh
        layers.append(nn.Linear(nin, 1))
        nn.init.constant_(layers[-1].bias, -2.)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).flatten()
