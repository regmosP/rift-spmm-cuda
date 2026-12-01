import argparse

import torch

from rift_spmm import build_symmetric_graph, make_operator
from train import GCN, dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--budget", type=int, default=None)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA-enabled PyTorch and Triton are required")
    ckpt = torch.load(a.checkpoint, map_location="cuda", weights_only=False)
    c = ckpt["config"]
    n, seed = c["n"], c["seed"]
    graph = build_symmetric_graph(n, c["degree"], seed, "cuda")
    spmm = make_operator(
        graph, a.budget or c["budget"], c["block_f"], c["num_warps"])
    x, labels, _, _ = dataset(n, c["in_dim"], c["classes"], seed, "cuda")
    model = GCN(c["in_dim"], c["hidden"], c["classes"]).cuda()
    model.load_state_dict(ckpt["model"])
    model.eval()
    with torch.inference_mode():
        logits = model(x, spmm)
        pred = logits.argmax(1)
        acc = (pred == labels).float().mean().item()
    print(f"nodes={n} accuracy_on_synthetic_labels={acc:.4f}")
    print("first_predictions:", pred[:20].cpu().tolist())


if __name__ == "__main__":
    main()
