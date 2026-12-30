"""Deterministic sparse/dense product for the multi-output ridge solver.

Each CSR output row has one owner and a fixed reduction tree. This avoids
run-to-run floating point variation from atomic updates in GPU SpMM, which
otherwise can accumulate over many conjugate gradient iterations.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _spmm(row_ptr, col_idx, values, dense, out, D:tl.constexpr,
          TILE:tl.constexpr, WIDTH:tl.constexpr):
    row = tl.program_id(0)
    start = tl.load(row_ptr + row)
    stop = tl.load(row_ptr + row + 1)
    lanes = tl.arange(0, TILE)
    j = tl.arange(0, WIDTH)
    acc = tl.zeros((TILE, WIDTH), dtype=tl.float32)
    for i in range(start, stop, TILE):
        ptr = i + lanes
        valid = ptr < stop
        col = tl.load(col_idx + ptr, valid, other=0)
        coef = tl.load(values + ptr, valid, other=0.)
        block = tl.load(dense + col[:, None] * D + j[None, :],
                        valid[:, None] & (j[None, :] < D), other=0.)
        acc += coef[:, None] * block
    tl.store(out + row * D + j, tl.sum(acc, axis=0), j < D)


class CSR:
    def __init__(self, x):
        self.rows = x.shape[0]
        self.indptr = torch.tensor(x.indptr, dtype=torch.int32, device='cuda')
        self.indices = torch.tensor(x.indices, dtype=torch.int32, device='cuda')
        self.values = torch.tensor(x.data, dtype=torch.float32, device='cuda')

    def __matmul__(self, x):
        d = x.size(1)
        out = x.new_empty((self.rows, d))
        width = triton.next_power_of_2(d)
        _spmm[(self.rows,)](self.indptr, self.indices, self.values, x.contiguous(), out,
                            D=d, TILE=64, WIDTH=width, num_warps=4)
        return out
