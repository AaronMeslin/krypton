//! Matmul benchmark: naive vs tiled vs SIMD vs OpenBLAS.
//!
//! Run with: cargo bench --bench matmul_bench
//! With parallel: cargo bench --bench matmul_bench --features parallel
//! Reports GFLOPS at 512², 1024², 2048². Uses median of 10 samples to reduce noise.
//!
//! Hardware counters (cache misses): On Linux, run under perf for L1/L2/L3 stats:
//!   perf stat -e cache-references,cache-misses,L1-dcache-load-misses cargo bench --bench matmul_bench

extern crate blas_src;

use std::time::Instant;

/// Number of timed runs per kernel; median is used to reduce noise.
const SAMPLES: usize = 10;

/// Thread counts for scaling benchmark.
const SCALING_THREADS: &[usize] = &[1, 2, 4, 8];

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

fn bench_kernel(name: &str, f: impl Fn(&[f32], &[f32], &mut [f32]), n: usize, warmup: usize) -> f64 {
    let a = random_matrix(n);
    let b = random_matrix(n);
    let mut c = vec![0.0f32; n * n];

    // Warmup
    for _ in 0..warmup {
        f(&a, &b, &mut c);
    }

    // Multiple samples; use median to reduce noise
    let mut times: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let mut c = vec![0.0f32; n * n];
            let start = Instant::now();
            f(&a, &b, &mut c);
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let elapsed = times[SAMPLES / 2]; // median
    let gf = gflops(n, elapsed);

    println!("  {:<12} {:>4}×{:<4}  {:>8.2} ms  {:>6.2} GFLOPS", name, n, n, elapsed * 1000.0, gf);
    gf
}

/// Build a rayon pool, optionally with thread pinning (Linux, `pinned` feature).
#[cfg(feature = "parallel")]
fn build_pool(num_threads: usize) -> rayon::ThreadPool {
    #[cfg(all(feature = "pinned", target_os = "linux"))]
    let builder = {
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .start_handler(move |idx| {
                use libc::{cpu_set_t, sched_setaffinity, CPU_SET, CPU_ZERO, SCHED_SELF};
                let mut cpuset: cpu_set_t = unsafe { std::mem::zeroed() };
                unsafe { CPU_ZERO(&mut cpuset) };
                unsafe { CPU_SET(idx, &mut cpuset) };
                let _ = unsafe {
                    sched_setaffinity(
                        SCHED_SELF as libc::pid_t,
                        std::mem::size_of::<cpu_set_t>(),
                        &cpuset,
                    )
                };
            })
    };

    #[cfg(not(all(feature = "pinned", target_os = "linux")))]
    let builder = rayon::ThreadPoolBuilder::new().num_threads(num_threads);

    builder.build().unwrap()
}

/// Benchmark a kernel with a fixed number of threads (for scaling).
#[cfg(feature = "parallel")]
fn bench_kernel_with_threads<F>(num_threads: usize, n: usize, f: F, warmup: usize) -> f64
where
    F: Fn(&[f32], &[f32], &mut [f32]) + Send + Sync,
{
    let pool = build_pool(num_threads);

    let a = random_matrix(n);
    let b = random_matrix(n);
    let mut c = vec![0.0f32; n * n];

    for _ in 0..warmup {
        pool.install(|| f(&a, &b, &mut c));
    }

    let mut times: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let mut c = vec![0.0f32; n * n];
            let start = Instant::now();
            pool.install(|| f(&a, &b, &mut c));
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let elapsed = times[SAMPLES / 2];
    let gf = gflops(n, elapsed);
    println!("  {:>2} threads   {:>4}×{:<4}  {:>8.2} ms  {:>6.2} GFLOPS", num_threads, n, n, elapsed * 1000.0, gf);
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
        let warmup = if n >= 2048 { 1 } else { 2 };

        let gf_naive = if n <= 1024 {
            bench_kernel("naive", |a, b, c| krypton::matmul::naive(a, b, c, n, n, n), n, warmup)
        } else {
            println!("  {:<12} {:>4}×{:<4}  (skipped — too slow)", "naive", n, n);
            0.0
        };

        let gf_tiled = bench_kernel("tiled", |a, b, c| krypton::matmul::tiled(a, b, c, n, n, n), n, warmup);

        if n >= 1024 {
            let _ = bench_kernel("tiled_l2", |a, b, c| krypton::matmul::tiled_l2(a, b, c, n, n, n), n, warmup);
        }

        #[cfg(feature = "parallel")]
        let _ = bench_kernel("parallel", |a, b, c| krypton::matmul::tiled_parallel(a, b, c, n, n, n), n, warmup);

        #[cfg(target_arch = "aarch64")]
        let gf_simd = bench_kernel("simd", |a, b, c| krypton::matmul::simd_tiled(a, b, c, n, n, n), n, warmup);
        #[cfg(target_arch = "x86_64")]
        let gf_simd = bench_kernel("simd", |a, b, c| krypton::matmul::avx2_tiled(a, b, c, n, n, n), n, warmup);
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let gf_simd = gf_tiled;

        #[cfg(all(feature = "parallel", target_arch = "x86_64"))]
        let gf_simd_par = bench_kernel("simd+par", |a, b, c| krypton::matmul::avx2_tiled_parallel(a, b, c, n, n, n), n, warmup);
        #[cfg(all(feature = "parallel", target_arch = "aarch64"))]
        let gf_simd_par = bench_kernel("simd+par", |a, b, c| krypton::matmul::simd_tiled_parallel(a, b, c, n, n, n), n, warmup);

        let gf_blas = bench_kernel("openblas", |a, b, c| openblas_sgemm(a, b, c, n), n, warmup);

        println!();
        if n <= 1024 && gf_naive > 0.0 {
            println!("  {} speedups vs naive: tiled {:.1}x, simd {:.1}x, openblas {:.1}x",
                n, gf_tiled / gf_naive, gf_simd / gf_naive, gf_blas / gf_naive);
        }
        println!("  {} SIMD = {:.1}% of OpenBLAS", n, gf_simd / gf_blas * 100.0);
        #[cfg(all(feature = "parallel", any(target_arch = "aarch64", target_arch = "x86_64")))]
        println!("  {} SIMD+par = {:.1}% of OpenBLAS", n, gf_simd_par / gf_blas * 100.0);
        println!();
    }

    // Thread scaling: SIMD+par with 1, 2, 4, 8 threads
    #[cfg(all(feature = "parallel", any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        println!("  {}", "=".repeat(50));
        println!("  Thread scaling (SIMD+par, 1024×1024)\n");
        println!("  {:<12} {:>9}  {:>11}  {:>12}", "Threads", "Size", "Time", "Throughput");
        println!("  {}", "-".repeat(50));

        let n = 1024;
        let warmup = 2;

        #[cfg(target_arch = "aarch64")]
        let kernel = |a: &[f32], b: &[f32], c: &mut [f32]| krypton::matmul::simd_tiled_parallel(a, b, c, n, n, n);
        #[cfg(target_arch = "x86_64")]
        let kernel = |a: &[f32], b: &[f32], c: &mut [f32]| krypton::matmul::avx2_tiled_parallel(a, b, c, n, n, n);

        let mut scaling_gf = Vec::new();
        for &nt in SCALING_THREADS {
            let gf = bench_kernel_with_threads(nt, n, kernel, warmup);
            scaling_gf.push((nt, gf));
        }
        println!();
        for (nt, gf) in &scaling_gf {
            println!("  {} threads: {:.1} GFLOPS ({:.1}x vs 1 thread)", nt, gf, gf / scaling_gf[0].1);
        }
        println!();
    }
}
