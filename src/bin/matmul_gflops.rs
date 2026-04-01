//! Quick matmul GFLOPS benchmark for SIMD+Parallel. Outputs JSON for scripting.
//!
//! Run: cargo run --release --bin matmul_gflops --features parallel

use krypton::matmul::{with_matmul_backend, MatmulBackend};
use std::time::Instant;

const SAMPLES: usize = 10;
const N: usize = 1024;

fn main() {
    let a: Vec<f32> = (0..N * N).map(|i| (i % 7) as f32 * 0.1).collect();
    let b: Vec<f32> = (0..N * N).map(|i| (i % 11) as f32 * 0.1).collect();
    let mut c = vec![0.0f32; N * N];

    for _ in 0..2 {
        with_matmul_backend(MatmulBackend::SimdPar, || {
            krypton::matmul::matmul_run(&a, &b, &mut c, N, N, N);
        });
    }

    let mut times: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let mut c = vec![0.0f32; N * N];
            let start = Instant::now();
            with_matmul_backend(MatmulBackend::SimdPar, || {
                krypton::matmul::matmul_run(&a, &b, &mut c, N, N, N);
            });
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let elapsed = times[SAMPLES / 2];
    let flops = 2.0 * (N as f64).powi(3);
    let gflops = flops / elapsed / 1e9;

    println!(r#"{{"n":{},"gflops":{:.2},"time_ms":{:.2}}}"#, N, gflops, elapsed * 1000.0);
}
