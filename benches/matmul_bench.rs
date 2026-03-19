//! Matmul benchmark: naive vs tiled vs SIMD vs OpenBLAS.
//!
//! Run with: cargo bench --bench matmul_bench
//! Reports GFLOPS for each kernel at 512², 1024², 2048².

extern crate blas_src;

use std::time::Instant;

fn random_matrix(n: usize) -> Vec<f32> {
    // Deterministic pseudo-random via simple LCG — no external crate needed
    let mut seed: u64 = 42;
    (0..n * n)
        .map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f32) / (u32::MAX as f32) - 0.5
        })
        .collect()
}

fn gflops(n: usize, elapsed_secs: f64) -> f64 {
    let flops = 2.0 * (n as f64).powi(3);
    flops / elapsed_secs / 1e9
}

fn bench_kernel(name: &str, f: impl Fn(&[f32], &[f32], &mut [f32]), n: usize, warmup: usize, iters: usize) -> f64 {
    let a = random_matrix(n);
    let b = random_matrix(n);
    let mut c = vec![0.0f32; n * n];

    // Warmup
    for _ in 0..warmup {
        f(&a, &b, &mut c);
    }

    // Timed runs
    let start = Instant::now();
    for _ in 0..iters {
        f(&a, &b, &mut c);
    }
    let elapsed = start.elapsed().as_secs_f64() / iters as f64;
    let gf = gflops(n, elapsed);

    println!("  {:<12} {:>4}×{:<4}  {:>8.2} ms  {:>6.2} GFLOPS", name, n, n, elapsed * 1000.0, gf);
    gf
}

fn openblas_sgemm(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    unsafe {
        cblas::sgemm(
            cblas::Layout::RowMajor,
            cblas::Transpose::None,
            cblas::Transpose::None,
            n as i32,  // m
            n as i32,  // n
            n as i32,  // k
            1.0,       // alpha
            a,
            n as i32,  // lda
            b,
            n as i32,  // ldb
            0.0,       // beta
            c,
            n as i32,  // ldc
        );
    }
}

fn main() {
    println!("\n=== Krypton MatMul Benchmark ===\n");
    println!("  {:<12} {:>9}  {:>11}  {:>12}", "Kernel", "Size", "Time", "Throughput");
    println!("  {}", "-".repeat(50));

    for &n in &[512, 1024, 2048] {
        // Scale iterations down for larger sizes
        let (warmup, iters) = match n {
            512 => (3, 10),
            1024 => (2, 5),
            _ => (1, 2),
        };

        let gf_naive = if n <= 1024 {
            bench_kernel("naive", |a, b, c| krypton::matmul::naive(a, b, c, n, n, n), n, warmup, iters)
        } else {
            println!("  {:<12} {:>4}×{:<4}  (skipped — too slow)", "naive", n, n);
            0.0
        };

        let gf_tiled = bench_kernel("tiled", |a, b, c| krypton::matmul::tiled(a, b, c, n, n, n), n, warmup, iters);

        #[cfg(target_arch = "aarch64")]
        let gf_simd = bench_kernel("simd", |a, b, c| krypton::matmul::simd_tiled(a, b, c, n, n, n), n, warmup, iters);
        #[cfg(not(target_arch = "aarch64"))]
        let gf_simd = gf_tiled;

        let gf_blas = bench_kernel("openblas", |a, b, c| openblas_sgemm(a, b, c, n), n, warmup, iters);

        println!();
        if n <= 1024 && gf_naive > 0.0 {
            println!("  {} speedups vs naive: tiled {:.1}x, simd {:.1}x, openblas {:.1}x",
                n, gf_tiled / gf_naive, gf_simd / gf_naive, gf_blas / gf_naive);
        }
        println!("  {} SIMD = {:.1}% of OpenBLAS throughput", n, gf_simd / gf_blas * 100.0);
        println!();
    }
}
