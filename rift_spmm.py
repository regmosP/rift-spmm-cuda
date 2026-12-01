"""RIFT-style segmented CSR SpMM prototype implemented with Triton CUDA kernels.

Y = A X, A in CSR. Long rows are split into NNZ-budgeted tasks. A first kernel
computes task partials; a second kernel reduces task partials per output row.
This avoids floating point atomics and gives deterministic task ownership.
"""
from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _direct_rows(RP, CI, AV, ROWS, X, Y,
                 F: tl.constexpr, BLOCK_F: tl.constexpr):
    rid = tl.program_id(0)
    row = tl.load(ROWS + rid)
    fb = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    begin = tl.load(RP + row)
    end = tl.load(RP + row + 1)
    acc = tl.full((BLOCK_F,), 0, tl.float32)
    for k in range(begin, end):
        a = tl.load(AV + k).to(tl.float32)
        c = tl.load(CI + k)
        xv = tl.load(X + c * F + fb, fb < F, other=0).to(tl.float32)
        acc += a * xv
    tl.store(Y + row * F + fb, acc, fb < F)


@triton.jit
def _partials_csr(CI, AV, TS, TE, X, P,
                  F: tl.constexpr,
                  BLOCK_F: tl.constexpr):
    task = tl.program_id(0)
    fb = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    begin = tl.load(TS + task)
    end = tl.load(TE + task)
    acc = tl.full((BLOCK_F,), 0, tl.float32)
    for k in range(begin, end):
        a = tl.load(AV + k).to(tl.float32)
        c = tl.load(CI + k)
        xv = tl.load(X + c * F + fb, fb < F, other=0).to(tl.float32)
        acc += a * xv
    tl.store(P + task * F + fb, acc, fb < F)


@triton.jit
def _reduce_long_rows(LONG_ROWS, RTP, P, Y,
                 F: tl.constexpr, BLOCK_F: tl.constexpr):
    rid = tl.program_id(0)
    row = tl.load(LONG_ROWS + rid)
    fb = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    # RTP indexes the compact list of long rows, not global CSR row ids.
    first = tl.load(RTP + rid)
    last = tl.load(RTP + rid + 1)
    acc = tl.full((BLOCK_F,), 0, tl.float32)
    for t in range(first, last):
        acc += tl.load(P + t * F + fb, fb < F, other=0).to(tl.float32)
    tl.store(Y + row * F + fb, acc, fb < F)


def _make_tasks(rowptr: torch.Tensor, budget: int):
    # CSR structure is immutable in the target workload; construct once on CPU.
    rp = rowptr.detach().cpu().tolist()
    short_rows, long_rows, starts, ends, long_task_ptr = [], [], [], [], [0]
    for r in range(len(rp) - 1):
        p, q = int(rp[r]), int(rp[r + 1])
        if q - p <= budget:
            short_rows.append(r)
            continue
        long_rows.append(r)
        while p < q:
            z = min(p + budget, q)
            starts.append(p); ends.append(z)
            p = z
        long_task_ptr.append(len(starts))
    dev = rowptr.device
    as_i64 = lambda x: torch.tensor(x, dtype=torch.int64, device=dev)
    return (as_i64(short_rows), as_i64(long_rows), as_i64(starts),
            as_i64(ends), as_i64(long_task_ptr))


class RIFTSpMM:
    """Fixed-structure hybrid CSR SpMM with long-row-only NNZ task splitting.

    Rows up to budget NNZ run directly and write the output once. Only longer
    rows generate partials and use the second reduction kernel.
    """
    def __init__(self, crow: torch.Tensor, col: torch.Tensor, val: torch.Tensor,
                 shape: Tuple[int, int], budget: int = 128,
                 block_f: int = 32, num_warps: int = 4):
        if not (crow.is_cuda and col.is_cuda and val.is_cuda):
            raise ValueError("RIFTSpMM expects CUDA CSR tensors")
        self.crow, self.col, self.val = crow, col, val
        self.m, self.k = shape
        if budget is None or budget <= 0:
            raise ValueError("budget must be a positive integer")
        if block_f not in (32, 64, 128) or num_warps not in (4, 8):
            raise ValueError("supported configurations: BLOCK_F={32,64,128}, warps={4,8}")
        self.budget = int(budget)
        self.block_f = int(block_f)
        self.num_warps = int(num_warps)
        (self.short_rows, self.long_rows, self.ts, self.te,
         self.long_rtp) = _make_tasks(crow, self.budget)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[0] != self.k:
            raise ValueError("x must have shape [A.shape[1], features]")
        if x.shape[1] == 0:
            raise ValueError("x must contain at least one feature")
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError("RIFTSpMM supports float16, bfloat16, and float32")
        if not x.is_contiguous():
            x = x.contiguous()
        f = x.shape[1]
        y = torch.empty((self.m, f), dtype=x.dtype, device=x.device)
        bf, nw = self.block_f, self.num_warps
        if self.short_rows.numel():
            _direct_rows[(self.short_rows.numel(), triton.cdiv(f, bf))](
                self.crow, self.col, self.val, self.short_rows, x, y,
                f, bf, num_warps=nw)
        nt = self.ts.numel()
        if nt:
            # Only long rows consume scratch; short rows have no partial records.
            p = torch.empty((nt, f), dtype=torch.float32, device=x.device)
            _partials_csr[(nt, triton.cdiv(f, bf))](
                self.col, self.val, self.ts, self.te, x, p, f, bf, num_warps=nw)
            _reduce_long_rows[(self.long_rows.numel(), triton.cdiv(f, bf))](
                self.long_rows, self.long_rtp, p, y, f, bf, num_warps=nw)
        return y

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return _RIFTFunction.apply(x, self)


class _RIFTFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, op: RIFTSpMM):
        ctx.op = op
        return op.forward(x)

    @staticmethod
    def backward(ctx, grad_y):
        # A's transpose is prepared once by the graph builder and cached here.
        op = ctx.op.transpose_op
        return op.forward(grad_y), None


def attach_transpose(op: RIFTSpMM, transpose_op: RIFTSpMM) -> RIFTSpMM:
    op.transpose_op = transpose_op
    return op


def csr_transpose(crow, col, val, shape):
    a = torch.sparse_csr_tensor(crow, col, val, size=shape, device=crow.device)
    at = a.transpose(0, 1).to_sparse_csr()
    return at.crow_indices(), at.col_indices(), at.values(), (shape[1], shape[0])


def build_symmetric_graph(n=2048, degree=16, seed=7, device="cuda"):
    """Deterministic synthetic undirected graph with self loops and normalized weights."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    src = torch.arange(n).repeat_interleave(degree)
    dst = torch.randint(0, n, (n * degree,), generator=gen)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    # Symmetrize and add self loops.
    row = torch.cat((src, dst, torch.arange(n)))
    col = torch.cat((dst, src, torch.arange(n)))
    val = torch.ones(row.numel(), dtype=torch.float32)
    coo = torch.sparse_coo_tensor(torch.stack((row, col)), val, (n, n)).coalesce()
    indices, values = coo.indices(), coo.values()
    deg = torch.bincount(indices[0], weights=values, minlength=n).clamp_min_(1)
    norm = values / torch.sqrt(deg[indices[0]] * deg[indices[1]])
    csr = torch.sparse_coo_tensor(indices, norm, (n, n)).coalesce().to_sparse_csr().to(device)
    return csr


def make_operator(csr: torch.Tensor, budget: int = 128,
                  block_f: int = 32, num_warps: int = 4):
    shape = tuple(csr.shape)
    args = (csr.crow_indices(), csr.col_indices(), csr.values())
    op = RIFTSpMM(*args, shape, budget, block_f, num_warps)
    tr = csr.transpose(0, 1).to_sparse_csr()
    top = RIFTSpMM(tr.crow_indices(), tr.col_indices(), tr.values(),
                   (shape[1], shape[0]), budget, block_f, num_warps)
    return attach_transpose(op, top)


def autotune_budget(csr: torch.Tensor, probe_x: torch.Tensor,
                    candidates=(32, 64, 128, 256),
                    configs=((32, 4), (64, 4)), warmup=2, repeats=5):
    """Calibration over row thresholds and feature tile/warp configurations.

    The selected configuration and measurements should be cached with the CSR
    structure in a production deployment. Tuning is intentionally explicit
    because it synchronizes the device and has one-time cost.
    """
    results = []
    best_op, best_ms = None, float("inf")
    for budget in candidates:
        for block_f, num_warps in configs:
            op = make_operator(csr, int(budget), int(block_f), int(num_warps))
            for _ in range(warmup):
                op.forward(probe_x)
            torch.cuda.synchronize()
            samples = []
            for _ in range(repeats):
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                op.forward(probe_x)
                stop.record()
                stop.synchronize()
                samples.append(start.elapsed_time(stop))
            samples.sort()
            median = samples[len(samples)//2]
            results.append((int(budget), int(block_f), int(num_warps), median))
            if median < best_ms:
                best_op, best_ms = op, median
    return best_op, results
