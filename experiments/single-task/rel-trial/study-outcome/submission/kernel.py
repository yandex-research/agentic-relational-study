"""Sparse/dense Gram utilities for the historical kernel regressions."""
import numpy as np
import torch
import scipy.sparse as sp

def gpu(x):
    return torch.as_tensor(x,device='cuda',dtype=torch.float32)


def gram(x,n):
    """x @ x[:n].T. Use GPU GEMM for the block containing frequent words."""
    if not sp.issparse(x):
        x = gpu(x)
        return x @ x[:n].T
    a = torch.zeros((x.shape[0],n),dtype=torch.float32,device='cuda')
    cols = np.asarray(x[:n].getnnz(axis=0)).ravel()
    frequent = cols >= 32
    if frequent.any():
        b=x[:,frequent].tocsc()
        for start in range(0,b.shape[1],8192):
            v=gpu(b[:,start:start+8192].toarray(order='C'))
            a.addmm_(v,v[:n].T)
    if (~frequent).any():
        b=x[:,~frequent].astype(np.float32).tocsr()
        a.add_(gpu((b@b[:n].T).toarray()))
    return a


