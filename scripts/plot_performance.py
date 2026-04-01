#!/usr/bin/env python3
"""
Generate performance graphs from benchmark results.
Requires: pip install matplotlib
Run from repo root: python scripts/plot_performance.py
Output: performance_bar.png, scaling_plot.png
"""

import matplotlib.pyplot as plt

# Hardcoded benchmark results (GFLOPS)
# Source: cargo bench --bench matmul_bench --features parallel

# Bar chart: 1024x1024
KERNELS_1024 = {
    "naive": 2.2,
    "tiled": 12.8,
    "parallel": 16.2,
    "simd": 19.5,
    "simd+par": 58.4,
    "openblas": 275,
}

# Line chart: matrix size vs GFLOPS
SIZES = [512, 1024, 2048]
SIMD_GFLOPS = [22, 19.5, 16.0]
SIMD_PAR_GFLOPS = [49, 58.4, 53.6]
OPENBLAS_GFLOPS = [235, 275, 366]


def bar_chart():
    """Bar chart: kernels vs GFLOPS at 1024x1024."""
    names = list(KERNELS_1024.keys())
    values = list(KERNELS_1024.values())
    plt.figure()
    plt.bar(names, values)
    plt.ylabel("GFLOPS")
    plt.title("Matmul throughput at 1024×1024")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("performance_bar.png")
    plt.close()
    print("Saved performance_bar.png")


def line_chart():
    """Line chart: matrix size vs GFLOPS for SIMD, SIMD+par, OpenBLAS."""
    plt.figure()
    plt.plot(SIZES, SIMD_GFLOPS, "o-", label="SIMD")
    plt.plot(SIZES, SIMD_PAR_GFLOPS, "s-", label="SIMD+par")
    plt.plot(SIZES, OPENBLAS_GFLOPS, "^-", label="OpenBLAS")
    plt.xlabel("Matrix size (N×N)")
    plt.ylabel("GFLOPS")
    plt.title("GFLOPS vs matrix size")
    plt.legend()
    plt.tight_layout()
    plt.savefig("scaling_plot.png")
    plt.close()
    print("Saved scaling_plot.png")


if __name__ == "__main__":
    bar_chart()
    line_chart()
