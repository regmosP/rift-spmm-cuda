# RIFT-SpMM CUDA prototype

This folder contains a Triton CUDA implementation of repeated CSR SpMM and a
two-layer GCN training/inference example. It is an optimization prototype; no
GPU benchmark has been run in this workspace and no speedup is claimed.

## Algorithm

For CSR `A` with shape `M x K` and dense `X` with shape `K x F`:

```
Y[i,f] = sum(p=rowptr[i] ... rowptr[i+1]-1) values[p] * X[col[p],f].
d_i = rowptr[i+1] - rowptr[i]
```

Given threshold `B`, rows with `d_i <= B` use a direct kernel. Each CTA owns
one row and feature tile, accumulates in FP32, and writes its output once. Rows
with `d_i > B` are divided into `q_i = ceil(d_i/B)` contiguous tasks:

```
P[i,t,f] = sum(p=s_it ... e_it-1) values[p] * X[col[p],f]
Y[i,f]   = sum(t=0 ... q_i-1) P[i,t,f]
```

Long-row partials are reduced by a separate kernel, without floating-point
atomics. Short rows use no partial buffer and are excluded from that reduction.
Empty rows are written as zero on the direct path. The custom autograd function
computes the input gradient by applying the same operator to a precomputed
transposed CSR matrix. CSR values are fixed; their gradients are not computed.

The calibrator chooses row threshold, feature tile and warp count by measured
median latency:

```
(B*, F*, W*) = argmin median_r T(A, X_probe; B, F_tile, W)
    B in {32,64,128,256}, (F_tile,W) in {(32,4),(64,4)}
```

This is one-time whole-operator calibration, not per-window online feedback.
It measures kernel execution on the target GPU; Python/CPU setup and tuning cost
must be reported separately. Cache the selected triple with the CSR structure
and feature width. The searched candidates do not prove a global optimum.

For `Q = sum_{i:d_i>B} ceil(d_i/B)` long-row tasks, arithmetic is
`O(nnz(A)*F + Q*F)`, and scratch is `O(Q*F)` FP32 values. Splitting reduces
long-row imbalance while adding task creation, scratch traffic and a reduction
launch. Direct rows avoid those costs. Which path wins depends on the GPU, row
distribution and feature width and must be measured.

## Files

- `rift_spmm.py`: Triton kernels, task construction, autograd and calibration.
- `train.py`: deterministic synthetic-data GCN training and checkpoint save.
- `infer.py`: checkpoint loading and inference on the same generated example.
- `requirements.txt`: pinned direct Python dependencies.

## Environment and run

Use Python 3.11+, an NVIDIA CUDA-capable GPU, a compatible NVIDIA driver, and
the pinned packages in `requirements.txt`. PyTorch CUDA wheels bundle the
user-mode CUDA runtime; install the wheel matching your platform from the
[PyTorch installation selector](https://pytorch.org/get-started/locally/).
Windows uses the Windows Triton build documented by the [Triton Windows project](https://github.com/triton-lang/triton-windows);
Linux uses upstream Triton. Compatible GPU architectures are version-dependent.

```
# First install the CUDA-enabled torch==2.15.0 wheel selected for your system.
python -m pip install -r requirements.txt
python train.py --epochs 30 --n 2048 --degree 16
python infer.py rift_gcn.pt
```

Disable calibration to use a fixed budget:

```
python train.py --no-autotune --budget 128
```

The sample graph and labels are synthetic and deterministic; it demonstrates
integration, not benchmark quality. Replace the graph and `dataset` function
with a real graph, features, labels, and train/validation splits for research.

## Publication evaluation still needed

Compare against cuSPARSE and relevant specialized SpMM systems. Report forward,
backward and end-to-end epoch time; preprocessing, calibration and memory costs;
numerical error; and results across graph sizes, degree skew, feature widths and
iteration counts. Ablate direct rows, splitting, the reduction pass and tuning.
