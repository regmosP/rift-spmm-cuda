import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from rift_spmm import build_symmetric_graph, make_operator, autotune_budget


class GCN(nn.Module):
    def __init__(self, in_dim=64, hidden=64, classes=8, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, classes, bias=True)
        self.dropout = dropout

    def forward(self, x, spmm):
        x = spmm(x @ self.fc1.weight.T)
        x = F.relu(x)
        x = F.dropout(x, self.dropout, training=self.training)
        x = spmm(x @ self.fc2.weight.T)
        return x + self.fc2.bias


def dataset(n, in_dim, classes, seed, device):
    g = torch.Generator(device="cpu").manual_seed(seed + 101)
    x = torch.randn(n, in_dim, generator=g)
    teacher = torch.randn(in_dim, classes, generator=g)
    labels = (x @ teacher).argmax(dim=1)
    perm = torch.randperm(n, generator=g)
    train = perm[: int(.6*n)].to(device)
    valid = perm[int(.6*n): int(.8*n)].to(device)
    return x.to(device), labels.to(device), train, valid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--degree", type=int, default=16)
    p.add_argument("--in-dim", type=int, default=64)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--classes", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--block-f", type=int, choices=(32, 64, 128), default=32)
    p.add_argument("--num-warps", type=int, choices=(4, 8), default=4)
    p.add_argument("--autotune", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output", default="rift_gcn.pt")
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA-enabled PyTorch and Triton are required")
    torch.manual_seed(a.seed)
    device = "cuda"
    graph = build_symmetric_graph(a.n, a.degree, a.seed, device)
    x, y, train_idx, valid_idx = dataset(a.n, a.in_dim, a.classes, a.seed, device)
    if a.autotune:
        probe = x @ torch.randn((a.in_dim, a.hidden), device=device)
        spmm, timings = autotune_budget(graph, probe)
        print("config_ms:", ", ".join(
            f"B{b}/F{bf}/W{nw}:{ms:.3f}" for b, bf, nw, ms in timings))
        a.budget = spmm.budget
        a.block_f = spmm.block_f
        a.num_warps = spmm.num_warps
    else:
        spmm = make_operator(graph, a.budget, a.block_f, a.num_warps)
    model = GCN(a.in_dim, a.hidden, a.classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=5e-4)

    for epoch in range(1, a.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(x, spmm)
        loss = F.cross_entropy(logits[train_idx], y[train_idx])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(x, spmm)
            val_acc = (val_logits[valid_idx].argmax(1) == y[valid_idx]).float().mean()
        print(f"epoch={epoch:03d} loss={loss.item():.4f} val_acc={val_acc.item():.4f}")

    ckpt = {
        "model": model.state_dict(),
        "config": vars(a),
        "description": "Synthetic graph and feature generator are deterministic from config seed.",
    }
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, a.output)
    print(f"saved checkpoint: {a.output}")


if __name__ == "__main__":
    main()
