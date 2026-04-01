#!/usr/bin/env python3
"""
Krypton vs PyTorch benchmark.

Compares:
- Krypton (SIMD + parallel)
- PyTorch (CPU backend)
- OpenBLAS via NumPy (optional, for matmul reference)

Run from repo root:
  python scripts/benchmark_vs_pytorch.py

Requires: torch, torchvision, numpy
  pip install -r scripts/requirements-benchmark.txt

Note: Use the same Python for pip and the script. If PyTorch fails to import,
  try: python -c "import torch; import torchvision"  # verify install
"""

import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_krypton_mnist() -> dict:
    """Run Krypton MNIST training (--fast --json)."""
    result = subprocess.run(
        ["cargo", "run", "--release", "--bin", "mnist_train", "--features", "mnist,parallel", "--", "--fast", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        print("Krypton MNIST failed:", result.stderr, file=sys.stderr)
        if "invalid gzip header" in (result.stderr or ""):
            print("  Hint: Corrupted MNIST data. Try: rm -rf data/ && run again", file=sys.stderr)
        return {}
    return json.loads(result.stdout.strip())


def run_krypton_matmul() -> dict:
    """Run Krypton matmul GFLOPS benchmark."""
    result = subprocess.run(
        ["cargo", "run", "--release", "--bin", "matmul_gflops", "--features", "parallel"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        print("Krypton matmul failed:", result.stderr, file=sys.stderr)
        return {}
    return json.loads(result.stdout.strip())


def bench_pytorch_matmul(n: int = 1024, samples: int = 10) -> float:
    """Benchmark PyTorch matmul (CPU) at n×n. Returns GFLOPS."""
    import torch
    torch.set_num_threads(torch.get_num_threads())
    a = torch.randn(n, n)
    b = torch.randn(n, n)
    torch.mm(a, b)  # warmup
    times = []
    for _ in range(samples):
        start = time.perf_counter()
        torch.mm(a, b)
        times.append(time.perf_counter() - start)
    times.sort()
    elapsed = times[len(times) // 2]
    flops = 2 * n**3
    return flops / elapsed / 1e9


def train_pytorch_mnist(epochs: int = 3) -> dict:
    """Train PyTorch MNIST (784→256→10, same as Krypton)."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Subset
        from torchvision import datasets, transforms
    except ImportError as e:
        raise ImportError(
            "PyTorch MNIST requires torch and torchvision. "
            "Run: pip install torch torchvision  (use same Python as this script)"
        ) from e

    torch.set_num_threads(torch.get_num_threads())

    # Match Krypton: normalize to [0,1], flatten 28×28→784, 50k train samples
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.flatten()),
    ])
    train_full = datasets.MNIST("./data", train=True, download=True, transform=transform)
    train = Subset(train_full, range(50_000))
    loader = DataLoader(train, batch_size=64, shuffle=True, num_workers=0)

    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 10),
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.CrossEntropyLoss()

    epoch_times = []
    for epoch in range(epochs):
        start = time.perf_counter()
        model.train()
        for x, y in loader:
            opt.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
        epoch_times.append(time.perf_counter() - start)

    total = sum(epoch_times)
    # Eval on test set (match Krypton)
    test_set = datasets.MNIST("./data", train=False, download=False, transform=transform)
    test_loader = DataLoader(test_set, batch_size=64)
    model.eval()
    correct, total_samples = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total_samples += len(y)
    acc = correct / total_samples

    return {
        "total_time_s": total,
        "epoch_time_avg_s": total / epochs,
        "accuracy": acc,
    }


def bench_numpy_matmul(n: int = 1024, samples: int = 10) -> float:
    """Benchmark NumPy matmul (uses OpenBLAS). Returns GFLOPS."""
    import numpy as np
    a = np.random.randn(n, n).astype(np.float32)
    b = np.random.randn(n, n).astype(np.float32)
    np.dot(a, b)  # warmup
    times = []
    for _ in range(samples):
        start = time.perf_counter()
        np.dot(a, b)
        times.append(time.perf_counter() - start)
    times.sort()
    elapsed = times[len(times) // 2]
    flops = 2 * n**3
    return flops / elapsed / 1e9


def main():
    print("=" * 70)
    print("Krypton vs PyTorch Benchmark (CPU)")
    print("=" * 70)

    # Verify PyTorch deps (script uses multiple Python envs - ensure correct one)
    try:
        import torch
        import torchvision
        _has_pytorch = True
    except ImportError:
        _has_pytorch = False
        print("\nWarning: torch/torchvision not found for this Python. PyTorch benchmarks will be skipped.")
        print("  pip install torch torchvision  # use same Python as: which python")

    # 1. Matmul GFLOPS
    print("\n[1/4] PyTorch matmul (1024×1024)...")
    if _has_pytorch:
        try:
            pytorch_gflops = bench_pytorch_matmul(1024)
            print(f"      PyTorch: {pytorch_gflops:.1f} GFLOPS")
        except Exception as e:
            print(f"      PyTorch failed: {e}")
            pytorch_gflops = None
    else:
        pytorch_gflops = None
        print("      (skipped)")

    print("\n[2/4] Krypton matmul (1024×1024)...")
    try:
        krypton_matmul = run_krypton_matmul()
        krypton_gflops = krypton_matmul.get("gflops", 0)
        print(f"      Krypton: {krypton_gflops:.1f} GFLOPS")
    except Exception as e:
        print(f"      Krypton failed: {e}")
        krypton_gflops = None

    print("\n[3/4] NumPy/OpenBLAS matmul (1024×1024)...")
    try:
        numpy_gflops = bench_numpy_matmul(1024)
        print(f"      NumPy:   {numpy_gflops:.1f} GFLOPS")
    except Exception as e:
        print(f"      NumPy failed: {e}")
        numpy_gflops = None

    # 2. MNIST training
    print("\n[4/4] MNIST training (3 epochs, 784→256→10)...")
    print("      PyTorch...")
    if _has_pytorch:
        try:
            pytorch_mnist = train_pytorch_mnist(3)
            print(f"      PyTorch: {pytorch_mnist['total_time_s']:.1f}s total, acc={pytorch_mnist['accuracy']:.4}")
        except Exception as e:
            print(f"      PyTorch failed: {e}")
            pytorch_mnist = {}
    else:
        pytorch_mnist = {}
        print("      PyTorch: (skipped)")

    print("      Krypton...")
    try:
        krypton_mnist = run_krypton_mnist()
        if krypton_mnist:
            print(f"      Krypton: {krypton_mnist['total_time_s']:.1f}s total, acc={krypton_mnist['accuracy']:.4}")
    except Exception as e:
        print(f"      Krypton failed: {e}")
        krypton_mnist = {}

    # 3. Summary table
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"\n{'Metric':<25} {'Krypton':<15} {'PyTorch':<15} {'NumPy/OpenBLAS':<15}")
    print("-" * 70)

    def row(label, k, p, n):
        k_str = f"{k:.1f}" if k is not None else "—"
        p_str = f"{p:.1f}" if p is not None else "—"
        n_str = f"{n:.1f}" if n is not None else "—"
        print(f"{label:<25} {k_str:<15} {p_str:<15} {n_str:<15}")

    row("Matmul GFLOPS (1024²)", krypton_gflops, pytorch_gflops, numpy_gflops)
    row("MNIST epoch time (s)", krypton_mnist.get("epoch_time_avg_s"), pytorch_mnist.get("epoch_time_avg_s"), None)
    row("MNIST total time (s)", krypton_mnist.get("total_time_s"), pytorch_mnist.get("total_time_s"), None)
    row("MNIST accuracy", krypton_mnist.get("accuracy"), pytorch_mnist.get("accuracy"), None)

    print("\n" + "=" * 70)
    print("Insights")
    print("=" * 70)
    print("""
• Krypton gives kernel-level control: switch backends (naive/tiled/SIMD/par) at runtime.
• PyTorch uses optimized BLAS under the hood; we compare our hand-tuned kernel.
• Where Krypton wins: transparency, no framework overhead, tunable for your workload.
• Where PyTorch wins: mature ecosystem, MKL/OpenBLAS integration, more optimizations.
""")


if __name__ == "__main__":
    main()
