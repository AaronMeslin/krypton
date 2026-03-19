//! Matrix multiplication kernels: naive, cache-tiled, and NEON SIMD.
//!
//! All kernels operate on contiguous row-major f32 slices.
//! The caller (Tensor::matmul) handles shape validation and contiguity.

/// Dispatch to the best available kernel.
/// Currently: naive → tiled → SIMD (as they're implemented).
pub fn matmul_dispatch(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    naive(a, b, c, m, n, k);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_naive_2x2() {
        // [[1, 2], [3, 4]] × [[5, 6], [7, 8]] = [[19, 22], [43, 50]]
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0, 8.0];
        let mut c = [0.0f32; 4];
        naive(&a, &b, &mut c, 2, 2, 2);
        assert_eq!(c, [19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn test_naive_non_square() {
        // [2,3] × [3,2] = [2,2]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut c = [0.0f32; 4];
        naive(&a, &b, &mut c, 2, 2, 3);
        // row 0: 1*7+2*9+3*11 = 7+18+33 = 58, 1*8+2*10+3*12 = 8+20+36 = 64
        // row 1: 4*7+5*9+6*11 = 28+45+66 = 139, 4*8+5*10+6*12 = 32+50+72 = 154
        assert_eq!(c, [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn test_naive_identity() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut c = [0.0f32; 9];
        naive(&a, &eye, &mut c, 3, 3, 3);
        assert_eq!(c, a);
    }
}
