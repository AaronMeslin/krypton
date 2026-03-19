//! Matrix multiplication kernels: naive, cache-tiled, and NEON SIMD.
//!
//! All kernels operate on contiguous row-major f32 slices.
//! The caller (Tensor::matmul) handles shape validation and contiguity.

// Tile size for cache-blocked matmul.
// 3 tiles of 64×64 × 4 bytes = 48KB, fits comfortably in Apple Silicon L1d (~128KB).
const TILE: usize = 64;

/// Dispatch to the best available kernel.
pub fn matmul_dispatch(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        simd_tiled(a, b, c, m, n, k);
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        tiled(a, b, c, m, n, k);
    }
}

/// Naive triple-loop matmul. A=[M,K], B=[K,N], C=[M,N].
///
/// Simple and correct — used as the baseline for testing optimized kernels.
pub fn naive(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}

/// Cache-tiled matmul. Blocks the loops so tiles of A, B, C fit in L1 cache.
///
/// Loop order: i-tiles, j-tiles, k-tiles. The k-tile loop accumulates into
/// the same C block, maximizing reuse of C in registers/L1.
pub fn tiled(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    // Zero output (tiles accumulate via +=)
    c.iter_mut().for_each(|x| *x = 0.0);

    for i0 in (0..m).step_by(TILE) {
        let i_end = (i0 + TILE).min(m);
        for j0 in (0..n).step_by(TILE) {
            let j_end = (j0 + TILE).min(n);
            for k0 in (0..k).step_by(TILE) {
                let k_end = (k0 + TILE).min(k);
                // Micro-kernel: multiply tile of A × tile of B, accumulate into tile of C
                for i in i0..i_end {
                    for p in k0..k_end {
                        let a_val = a[i * k + p];
                        for j in j0..j_end {
                            c[i * n + j] += a_val * b[p * n + j];
                        }
                    }
                }
            }
        }
    }
}

/// NEON SIMD tiled matmul for aarch64.
///
/// Uses the same tile blocking as `tiled`, but the innermost j-loop
/// processes 4 floats at a time using NEON FMA instructions.
#[cfg(target_arch = "aarch64")]
pub fn simd_tiled(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    use std::arch::aarch64::*;

    c.iter_mut().for_each(|x| *x = 0.0);

    for i0 in (0..m).step_by(TILE) {
        let i_end = (i0 + TILE).min(m);
        for j0 in (0..n).step_by(TILE) {
            let j_end = (j0 + TILE).min(n);
            for k0 in (0..k).step_by(TILE) {
                let k_end = (k0 + TILE).min(k);
                for i in i0..i_end {
                    for p in k0..k_end {
                        let a_val = a[i * k + p];
                        // SAFETY: vld1q/vst1q read/write 4 aligned f32s.
                        // We ensure j+4 <= j_end before using SIMD.
                        let a_vec = unsafe { vdupq_n_f32(a_val) };
                        let mut j = j0;
                        // SIMD loop: 4 elements at a time
                        while j + 4 <= j_end {
                            unsafe {
                                let b_vec = vld1q_f32(b.as_ptr().add(p * n + j));
                                let c_ptr = c.as_mut_ptr().add(i * n + j);
                                let c_vec = vld1q_f32(c_ptr);
                                let result = vfmaq_f32(c_vec, a_vec, b_vec);
                                vst1q_f32(c_ptr, result);
                            }
                            j += 4;
                        }
                        // Scalar tail for remaining elements
                        while j < j_end {
                            c[i * n + j] += a_val * b[p * n + j];
                            j += 1;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_2x2() -> ([f32; 4], [f32; 4], [f32; 4]) {
        // [[1, 2], [3, 4]] × [[5, 6], [7, 8]] = [[19, 22], [43, 50]]
        ([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [19.0, 22.0, 43.0, 50.0])
    }

    fn reference_non_square() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        // [2,3] × [3,2] = [2,2]
        (
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            vec![58.0, 64.0, 139.0, 154.0],
        )
    }

    // ── Naive tests ─────────────────────────────────────────────

    #[test]
    fn test_naive_2x2() {
        let (a, b, expected) = reference_2x2();
        let mut c = [0.0f32; 4];
        naive(&a, &b, &mut c, 2, 2, 2);
        assert_eq!(c, expected);
    }

    #[test]
    fn test_naive_non_square() {
        let (a, b, expected) = reference_non_square();
        let mut c = vec![0.0f32; 4];
        naive(&a, &b, &mut c, 2, 2, 3);
        assert_eq!(c, expected);
    }

    #[test]
    fn test_naive_identity() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut c = [0.0f32; 9];
        naive(&a, &eye, &mut c, 3, 3, 3);
        assert_eq!(c, a);
    }

    // ── Tiled tests ─────────────────────────────────────────────

    #[test]
    fn test_tiled_2x2() {
        let (a, b, expected) = reference_2x2();
        let mut c = [0.0f32; 4];
        tiled(&a, &b, &mut c, 2, 2, 2);
        assert_eq!(c, expected);
    }

    #[test]
    fn test_tiled_non_square() {
        let (a, b, expected) = reference_non_square();
        let mut c = vec![0.0f32; 4];
        tiled(&a, &b, &mut c, 2, 2, 3);
        assert_eq!(c, expected);
    }

    #[test]
    fn test_tiled_large_matches_naive() {
        // 128×128: exceeds one tile, tests tile boundary handling
        let n = 128;
        let a: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..n * n).map(|i| (i % 11) as f32 * 0.1).collect();
        let mut c_naive = vec![0.0f32; n * n];
        let mut c_tiled = vec![0.0f32; n * n];

        naive(&a, &b, &mut c_naive, n, n, n);
        tiled(&a, &b, &mut c_tiled, n, n, n);

        for i in 0..n * n {
            assert!(
                (c_naive[i] - c_tiled[i]).abs() < 1e-3,
                "mismatch at {}: naive={}, tiled={}",
                i, c_naive[i], c_tiled[i]
            );
        }
    }

    // ── SIMD tests ──────────────────────────────────────────────

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_simd_2x2() {
        let (a, b, expected) = reference_2x2();
        let mut c = [0.0f32; 4];
        simd_tiled(&a, &b, &mut c, 2, 2, 2);
        assert_eq!(c, expected);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_simd_non_square() {
        let (a, b, expected) = reference_non_square();
        let mut c = vec![0.0f32; 4];
        simd_tiled(&a, &b, &mut c, 2, 2, 3);
        assert_eq!(c, expected);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn test_simd_large_matches_naive() {
        let n = 256;
        let a: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..n * n).map(|i| (i % 11) as f32 * 0.1).collect();
        let mut c_naive = vec![0.0f32; n * n];
        let mut c_simd = vec![0.0f32; n * n];

        naive(&a, &b, &mut c_naive, n, n, n);
        simd_tiled(&a, &b, &mut c_simd, n, n, n);

        for i in 0..n * n {
            assert!(
                (c_naive[i] - c_simd[i]).abs() < 1e-2,
                "mismatch at {}: naive={}, simd={}",
                i, c_naive[i], c_simd[i]
            );
        }
    }

    // ── Dispatch test ───────────────────────────────────────────

    #[test]
    fn test_dispatch_matches_naive() {
        let n = 64;
        let a: Vec<f32> = (0..n * n).map(|i| (i % 13) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 * 0.1).collect();
        let mut c_naive = vec![0.0f32; n * n];
        let mut c_dispatch = vec![0.0f32; n * n];

        naive(&a, &b, &mut c_naive, n, n, n);
        matmul_dispatch(&a, &b, &mut c_dispatch, n, n, n);

        for i in 0..n * n {
            assert!(
                (c_naive[i] - c_dispatch[i]).abs() < 1e-3,
                "dispatch mismatch at {}: naive={}, dispatch={}",
                i, c_naive[i], c_dispatch[i]
            );
        }
    }
}
