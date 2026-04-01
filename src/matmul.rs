//! Matrix multiplication kernels: naive, cache-tiled, NEON (aarch64), and AVX2 (x86_64).
//!
//! All kernels operate on contiguous row-major f32 slices.
//! The caller (Tensor::matmul) handles shape validation and contiguity.

// L1 tile: 3 × 64×64 × 4 bytes ≈ 48KB, fits in L1d (~128KB).
const TILE: usize = 64;

// L2 tile: outer blocking for matrices that exceed L1. 3 × 256×256 × 4 bytes ≈ 768KB.
const L2_TILE: usize = 256;

// Parallel row chunk: 128 rows per task for better load balance than 64.
#[cfg(feature = "parallel")]
const PAR_CHUNK_ROWS: usize = 128;

// Register block: MR×NR output block kept in registers. Reduces loads/stores.
// AVX2: 8-wide, so NR=8. MR=4 uses 4 accumulators (one per row).
#[cfg(target_arch = "x86_64")]
const MR: usize = 4;
#[cfg(target_arch = "x86_64")]
const NR: usize = 8;
// NEON: 4-wide, NR=4. MR=4 uses 4 accumulators.
#[cfg(target_arch = "aarch64")]
const MR: usize = 4;
#[cfg(target_arch = "aarch64")]
const NR: usize = 4;

/// Matmul backend for runtime kernel selection (e.g. MNIST training benchmarks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatmulBackend {
    Naive,
    Tiled,
    Simd,
    SimdPar,
}

thread_local! {
    static MATMUL_BACKEND: std::cell::RefCell<Option<MatmulBackend>> = std::cell::RefCell::new(None);
}

/// Run closure with the given matmul backend. All matmuls during the closure use this backend.
pub fn with_matmul_backend<R, F: FnOnce() -> R>(backend: MatmulBackend, f: F) -> R {
    MATMUL_BACKEND.with(|cell| {
        let prev = *cell.borrow();
        *cell.borrow_mut() = Some(backend);
        let result = f();
        *cell.borrow_mut() = prev;
        result
    })
}

/// Run matmul with backend selection. Uses thread-local override if set, else default.
pub fn matmul_run(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    MATMUL_BACKEND.with(|cell| {
        let backend = *cell.borrow();
        match backend {
            Some(be) => matmul_with_backend(a, b, c, m, n, k, be),
            None => matmul_dispatch(a, b, c, m, n, k),
        }
    })
}

/// Run matmul with explicit backend.
pub fn matmul_with_backend(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    backend: MatmulBackend,
) {
    match backend {
        MatmulBackend::Naive => naive(a, b, c, m, n, k),
        MatmulBackend::Tiled => tiled(a, b, c, m, n, k),
        MatmulBackend::Simd => {
            #[cfg(target_arch = "aarch64")]
            simd_tiled(a, b, c, m, n, k);
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    unsafe { avx2_tiled(a, b, c, m, n, k) }
                } else {
                    tiled(a, b, c, m, n, k)
                }
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            tiled(a, b, c, m, n, k);
        }
        MatmulBackend::SimdPar => {
            #[cfg(all(feature = "parallel", target_arch = "aarch64"))]
            simd_tiled_parallel(a, b, c, m, n, k);
            #[cfg(all(feature = "parallel", target_arch = "x86_64"))]
            avx2_tiled_parallel(a, b, c, m, n, k);
            #[cfg(all(feature = "parallel", not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
            tiled_parallel(a, b, c, m, n, k);
            #[cfg(not(feature = "parallel"))]
            {
                #[cfg(target_arch = "aarch64")]
                simd_tiled(a, b, c, m, n, k);
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx2") {
                        unsafe { avx2_tiled(a, b, c, m, n, k) }
                    } else {
                        tiled(a, b, c, m, n, k)
                    }
                }
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                tiled(a, b, c, m, n, k);
            }
        }
    }
}

/// Dispatch to the best available kernel.
pub fn matmul_dispatch(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        simd_tiled(a, b, c, m, n, k);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            avx2_tiled(a, b, c, m, n, k);
        } else {
            tiled(a, b, c, m, n, k);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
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

/// L2-blocked tiled matmul. Outer loop over L2 blocks, inner over L1 tiles.
/// Helps when matrices exceed L1; keeps working set in L2 (~256KB–1MB).
pub fn tiled_l2(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    c.iter_mut().for_each(|x| *x = 0.0);

    for i0 in (0..m).step_by(L2_TILE) {
        let i0_end = (i0 + L2_TILE).min(m);
        for j0 in (0..n).step_by(L2_TILE) {
            let j0_end = (j0 + L2_TILE).min(n);
            for k0 in (0..k).step_by(L2_TILE) {
                let k0_end = (k0 + L2_TILE).min(k);
                for ii in (i0..i0_end).step_by(TILE) {
                    let i_end = (ii + TILE).min(i0_end);
                    for jj in (j0..j0_end).step_by(TILE) {
                        let j_end = (jj + TILE).min(j0_end);
                        for kk in (k0..k0_end).step_by(TILE) {
                            let k_end = (kk + TILE).min(k0_end);
                            for i in ii..i_end {
                                for p in kk..k_end {
                                    let a_val = a[i * k + p];
                                    for j in jj..j_end {
                                        c[i * n + j] += a_val * b[p * n + j];
                                    }
                                }
                            }
                        }
                    }
                }
            }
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
/// Optimized: 4×4 register blocking + B-tile packing for contiguous loads.
#[cfg(target_arch = "aarch64")]
pub fn simd_tiled(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    use std::arch::aarch64::*;

    c.iter_mut().for_each(|x| *x = 0.0);

    let mut b_packed = vec![0.0f32; TILE * TILE];

    for i0 in (0..m).step_by(TILE) {
        let i_end = (i0 + TILE).min(m);
        let i_tile = i_end - i0;
        for j0 in (0..n).step_by(TILE) {
            let j_end = (j0 + TILE).min(n);
            let n_tile = j_end - j0;

            for k0 in (0..k).step_by(TILE) {
                let k_end = (k0 + TILE).min(k);
                let k_tile = k_end - k0;

                for p in 0..k_tile {
                    for j in 0..n_tile {
                        b_packed[p * n_tile + j] = b[(k0 + p) * n + j0 + j];
                    }
                }

                for ii in (0..i_tile).step_by(MR) {
                    let i_limit = (ii + MR).min(i_tile);
                    for jj in (0..n_tile).step_by(NR) {
                        let j_limit = (jj + NR).min(n_tile);
                        if i_limit - ii < MR || j_limit - jj < NR {
                            for i in ii..i_limit {
                                for j in jj..j_limit {
                                    let mut sum = c[(i0 + i) * n + j0 + j];
                                    for p in 0..k_tile {
                                        sum += a[(i0 + i) * k + k0 + p] * b_packed[p * n_tile + j];
                                    }
                                    c[(i0 + i) * n + j0 + j] = sum;
                                }
                            }
                            continue;
                        }

                        unsafe {
                            let c_ptr = c.as_mut_ptr().add((i0 + ii) * n + j0 + jj);
                            let mut acc0 = vld1q_f32(c_ptr);
                            let mut acc1 = vld1q_f32(c_ptr.add(n));
                            let mut acc2 = vld1q_f32(c_ptr.add(2 * n));
                            let mut acc3 = vld1q_f32(c_ptr.add(3 * n));

                            for p in 0..k_tile {
                                let a0 = a[(i0 + ii) * k + k0 + p];
                                let a1 = a[(i0 + ii + 1) * k + k0 + p];
                                let a2 = a[(i0 + ii + 2) * k + k0 + p];
                                let a3 = a[(i0 + ii + 3) * k + k0 + p];

                                let b_row = b_packed.as_ptr().add(p * n_tile + jj);
                                let b_vec = vld1q_f32(b_row);

                                acc0 = vfmaq_n_f32(acc0, b_vec, a0);
                                acc1 = vfmaq_n_f32(acc1, b_vec, a1);
                                acc2 = vfmaq_n_f32(acc2, b_vec, a2);
                                acc3 = vfmaq_n_f32(acc3, b_vec, a3);
                            }

                            vst1q_f32(c_ptr, acc0);
                            vst1q_f32(c_ptr.add(n), acc1);
                            vst1q_f32(c_ptr.add(2 * n), acc2);
                            vst1q_f32(c_ptr.add(3 * n), acc3);
                        }
                    }
                }
            }
        }
    }
}

/// AVX2 SIMD tiled matmul for x86_64.
///
/// Uses the same tile blocking as `tiled`, but the innermost j-loop
/// processes 8 floats at a time using AVX2 FMA instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_tiled_impl(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    use std::arch::x86_64::*;

    c.iter_mut().for_each(|x| *x = 0.0);

    for i0 in (0..m).step_by(TILE) {
        let i_end = (i0 + TILE).min(m);
        for j0 in (0..n).step_by(TILE) {
            let j_end = (j0 + TILE).min(n);
            for k0 in (0..k).step_by(TILE) {
                let k_end = (k0 + TILE).min(k);
                for i in i0..i_end {
                    for p in k0..k_end {
                        let a_val = *a.get_unchecked(i * k + p);
                        let a_vec = _mm256_set1_ps(a_val);
                        let mut j = j0;
                        // 2x unroll: 16 floats per iteration
                        while j + 16 <= j_end {
                            let b_ptr = b.as_ptr().add(p * n + j);
                            let c_ptr = c.as_mut_ptr().add(i * n + j);
                            let b0 = _mm256_loadu_ps(b_ptr);
                            let c0 = _mm256_loadu_ps(c_ptr);
                            _mm256_storeu_ps(c_ptr, _mm256_fmadd_ps(a_vec, b0, c0));
                            let b1 = _mm256_loadu_ps(b_ptr.add(8));
                            let c1 = _mm256_loadu_ps(c_ptr.add(8));
                            _mm256_storeu_ps(c_ptr.add(8), _mm256_fmadd_ps(a_vec, b1, c1));
                            j += 16;
                        }
                        while j + 8 <= j_end {
                            let b_ptr = b.as_ptr().add(p * n + j);
                            let c_ptr = c.as_mut_ptr().add(i * n + j);
                            let b_vec = _mm256_loadu_ps(b_ptr);
                            let c_vec = _mm256_loadu_ps(c_ptr);
                            _mm256_storeu_ps(c_ptr, _mm256_fmadd_ps(a_vec, b_vec, c_vec));
                            j += 8;
                        }
                        while j < j_end {
                            *c.get_unchecked_mut(i * n + j) += a_val * *b.get_unchecked(p * n + j);
                            j += 1;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub fn avx2_tiled(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    if std::arch::is_x86_feature_detected!("avx2") {
        unsafe { avx2_tiled_opt_impl(a, b, c, m, n, k) }
    } else {
        tiled(a, b, c, m, n, k)
    }
}

/// Optimized AVX2 kernel: register blocking (4×8) + B-tile packing for contiguous loads.
/// Packing: b_packed[p*n_tile + j] = B[k0+p, j0+j] so each row of B is contiguous.
/// Micro-kernel keeps 4×8 accumulators in registers, one k-dimension iteration per FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_tiled_opt_impl(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    use std::arch::x86_64::*;

    c.iter_mut().for_each(|x| *x = 0.0);

    let mut b_packed = vec![0.0f32; TILE * TILE];

    for i0 in (0..m).step_by(TILE) {
        let i_end = (i0 + TILE).min(m);
        let i_tile = i_end - i0;
        for j0 in (0..n).step_by(TILE) {
            let j_end = (j0 + TILE).min(n);
            let n_tile = j_end - j0;

            for k0 in (0..k).step_by(TILE) {
                let k_end = (k0 + TILE).min(k);
                let k_tile = k_end - k0;

                // Pack B: b_packed[p * n_tile + j] = B[k0+p, j0+j]. Row p of B tile is contiguous.
                for p in 0..k_tile {
                    for j in 0..n_tile {
                        *b_packed.get_unchecked_mut(p * n_tile + j) =
                            *b.get_unchecked((k0 + p) * n + j0 + j);
                    }
                }

                // Micro-kernel: 4×8 register block. Full blocks only for clean SIMD.
                for ii in (0..i_tile).step_by(MR) {
                    let i_limit = (ii + MR).min(i_tile);
                    for jj in (0..n_tile).step_by(NR) {
                        let j_limit = (jj + NR).min(n_tile);
                        if i_limit - ii < MR || j_limit - jj < NR {
                            // Scalar fallback for partial block
                            for i in ii..i_limit {
                                for j in jj..j_limit {
                                    let mut sum = *c.get_unchecked((i0 + i) * n + j0 + j);
                                    for p in 0..k_tile {
                                        sum += *a.get_unchecked((i0 + i) * k + k0 + p)
                                            * *b_packed.get_unchecked(p * n_tile + j);
                                    }
                                    *c.get_unchecked_mut((i0 + i) * n + j0 + j) = sum;
                                }
                            }
                            continue;
                        }

                        // Load accumulators from C (zeros on first k0, accumulated thereafter)
                        let c_ptr = c.as_mut_ptr().add((i0 + ii) * n + j0 + jj);
                        let mut acc0 = _mm256_loadu_ps(c_ptr);
                        let mut acc1 = _mm256_loadu_ps(c_ptr.add(n));
                        let mut acc2 = _mm256_loadu_ps(c_ptr.add(2 * n));
                        let mut acc3 = _mm256_loadu_ps(c_ptr.add(3 * n));

                        // Hot loop: 4×8 outer product, k_tile iterations. Prefetch next B row.
                        for p in 0..k_tile {
                            let a0 = *a.get_unchecked((i0 + ii) * k + k0 + p);
                            let a1 = *a.get_unchecked((i0 + ii + 1) * k + k0 + p);
                            let a2 = *a.get_unchecked((i0 + ii + 2) * k + k0 + p);
                            let a3 = *a.get_unchecked((i0 + ii + 3) * k + k0 + p);

                            let b_row = b_packed.as_ptr().add(p * n_tile + jj);
                            if p + 2 < k_tile {
                                let next_b = b_packed.as_ptr().add((p + 2) * n_tile + jj) as *const i8;
                                _mm_prefetch(next_b, _MM_HINT_T0);
                            }
                            let b_vec = _mm256_loadu_ps(b_row);

                            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0), b_vec, acc0);
                            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1), b_vec, acc1);
                            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2), b_vec, acc2);
                            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3), b_vec, acc3);
                        }

                        _mm256_storeu_ps(c_ptr, acc0);
                        _mm256_storeu_ps(c_ptr.add(n), acc1);
                        _mm256_storeu_ps(c_ptr.add(2 * n), acc2);
                        _mm256_storeu_ps(c_ptr.add(3 * n), acc3);
                    }
                }
            }
        }
    }
}

/// AVX2 tiled + rayon parallel. Splits rows across threads, each runs AVX2 micro-kernel.
#[cfg(all(target_arch = "x86_64", feature = "parallel"))]
pub fn avx2_tiled_parallel(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    if !std::arch::is_x86_feature_detected!("avx2") {
        tiled_parallel(a, b, c, m, n, k);
        return;
    }
    use rayon::prelude::*;

    c.fill(0.0);
    let row_chunk_elems = PAR_CHUNK_ROWS * n;
    c.par_chunks_mut(row_chunk_elems)
        .enumerate()
        .for_each(|(block_idx, chunk)| {
            let i0 = block_idx * PAR_CHUNK_ROWS;
            let rows_in_chunk = chunk.len() / n;
            unsafe { avx2_tile_block(a, b, chunk, i0, rows_in_chunk, n, k) }
        });
}

#[cfg(all(target_arch = "x86_64", feature = "parallel"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2_tile_block(
    a: &[f32],
    b: &[f32],
    c_chunk: &mut [f32],
    i0: usize,
    rows_in_chunk: usize,
    n: usize,
    k: usize,
) {
    use std::arch::x86_64::*;

    let mut b_packed = vec![0.0f32; TILE * TILE];

    for j0 in (0..n).step_by(TILE) {
        let j_end = (j0 + TILE).min(n);
        let n_tile = j_end - j0;
        for k0 in (0..k).step_by(TILE) {
            let k_end = (k0 + TILE).min(k);
            let k_tile = k_end - k0;

            for p in 0..k_tile {
                for j in 0..n_tile {
                    *b_packed.get_unchecked_mut(p * n_tile + j) =
                        *b.get_unchecked((k0 + p) * n + j0 + j);
                }
            }

            for ii in (0..rows_in_chunk).step_by(MR) {
                let i_limit = (ii + MR).min(rows_in_chunk);
                for jj in (0..n_tile).step_by(NR) {
                    let j_limit = (jj + NR).min(n_tile);
                    if i_limit - ii < MR || j_limit - jj < NR {
                        for i in ii..i_limit {
                            for j in jj..j_limit {
                                let mut sum = *c_chunk.get_unchecked(i * n + j0 + j);
                                for p in 0..k_tile {
                                    sum += *a.get_unchecked((i0 + i) * k + k0 + p)
                                        * *b_packed.get_unchecked(p * n_tile + j);
                                }
                                *c_chunk.get_unchecked_mut(i * n + j0 + j) = sum;
                            }
                        }
                        continue;
                    }

                    let c_ptr = c_chunk.as_mut_ptr().add(ii * n + j0 + jj);
                    let mut acc0 = _mm256_loadu_ps(c_ptr);
                    let mut acc1 = _mm256_loadu_ps(c_ptr.add(n));
                    let mut acc2 = _mm256_loadu_ps(c_ptr.add(2 * n));
                    let mut acc3 = _mm256_loadu_ps(c_ptr.add(3 * n));

                    for p in 0..k_tile {
                        let a0 = *a.get_unchecked((i0 + ii) * k + k0 + p);
                        let a1 = *a.get_unchecked((i0 + ii + 1) * k + k0 + p);
                        let a2 = *a.get_unchecked((i0 + ii + 2) * k + k0 + p);
                        let a3 = *a.get_unchecked((i0 + ii + 3) * k + k0 + p);
                        let b_row = b_packed.as_ptr().add(p * n_tile + jj);
                        let b_vec = _mm256_loadu_ps(b_row);
                        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0), b_vec, acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1), b_vec, acc1);
                        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2), b_vec, acc2);
                        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3), b_vec, acc3);
                    }

                    _mm256_storeu_ps(c_ptr, acc0);
                    _mm256_storeu_ps(c_ptr.add(n), acc1);
                    _mm256_storeu_ps(c_ptr.add(2 * n), acc2);
                    _mm256_storeu_ps(c_ptr.add(3 * n), acc3);
                }
            }
        }
    }
}

/// NEON tiled + rayon parallel.
#[cfg(all(target_arch = "aarch64", feature = "parallel"))]
pub fn simd_tiled_parallel(a: &[f32], b: &[f32], c: &mut [f32], _m: usize, n: usize, k: usize) {
    use rayon::prelude::*;

    c.fill(0.0);
    let row_chunk_elems = PAR_CHUNK_ROWS * n;
    c.par_chunks_mut(row_chunk_elems)
        .enumerate()
        .for_each(|(block_idx, chunk)| {
            let i0 = block_idx * PAR_CHUNK_ROWS;
            let rows_in_chunk = chunk.len() / n;
            simd_tile_block(a, b, chunk, i0, rows_in_chunk, n, k)
        });
}

#[cfg(all(target_arch = "aarch64", feature = "parallel"))]
fn simd_tile_block(
    a: &[f32],
    b: &[f32],
    c_chunk: &mut [f32],
    i0: usize,
    rows_in_chunk: usize,
    n: usize,
    k: usize,
) {
    use std::arch::aarch64::*;

    let mut b_packed = vec![0.0f32; TILE * TILE];

    for j0 in (0..n).step_by(TILE) {
        let j_end = (j0 + TILE).min(n);
        let n_tile = j_end - j0;
        for k0 in (0..k).step_by(TILE) {
            let k_end = (k0 + TILE).min(k);
            let k_tile = k_end - k0;

            for p in 0..k_tile {
                for j in 0..n_tile {
                    b_packed[p * n_tile + j] = b[(k0 + p) * n + j0 + j];
                }
            }

            for ii in (0..rows_in_chunk).step_by(MR) {
                let i_limit = (ii + MR).min(rows_in_chunk);
                for jj in (0..n_tile).step_by(NR) {
                    let j_limit = (jj + NR).min(n_tile);
                    if i_limit - ii < MR || j_limit - jj < NR {
                        for i in ii..i_limit {
                            for j in jj..j_limit {
                                let mut sum = c_chunk[i * n + j0 + j];
                                for p in 0..k_tile {
                                    sum += a[(i0 + i) * k + k0 + p] * b_packed[p * n_tile + j];
                                }
                                c_chunk[i * n + j0 + j] = sum;
                            }
                        }
                        continue;
                    }

                    unsafe {
                        let c_ptr = c_chunk.as_mut_ptr().add(ii * n + j0 + jj);
                        let mut acc0 = vld1q_f32(c_ptr);
                        let mut acc1 = vld1q_f32(c_ptr.add(n));
                        let mut acc2 = vld1q_f32(c_ptr.add(2 * n));
                        let mut acc3 = vld1q_f32(c_ptr.add(3 * n));

                        for p in 0..k_tile {
                            let a0 = a[(i0 + ii) * k + k0 + p];
                            let a1 = a[(i0 + ii + 1) * k + k0 + p];
                            let a2 = a[(i0 + ii + 2) * k + k0 + p];
                            let a3 = a[(i0 + ii + 3) * k + k0 + p];
                            let b_row = b_packed.as_ptr().add(p * n_tile + jj);
                            let b_vec = vld1q_f32(b_row);
                            acc0 = vfmaq_n_f32(acc0, b_vec, a0);
                            acc1 = vfmaq_n_f32(acc1, b_vec, a1);
                            acc2 = vfmaq_n_f32(acc2, b_vec, a2);
                            acc3 = vfmaq_n_f32(acc3, b_vec, a3);
                        }

                        vst1q_f32(c_ptr, acc0);
                        vst1q_f32(c_ptr.add(n), acc1);
                        vst1q_f32(c_ptr.add(2 * n), acc2);
                        vst1q_f32(c_ptr.add(3 * n), acc3);
                    }
                }
            }
        }
    }
}

/// Parallel cache-tiled matmul using rayon.
///
/// Splits output into row-tile chunks; each task gets exclusive mutable access to its rows.
/// Requires the `parallel` feature.
#[cfg(feature = "parallel")]
pub fn tiled_parallel(a: &[f32], b: &[f32], c: &mut [f32], _m: usize, n: usize, k: usize) {
    use rayon::prelude::*;

    c.fill(0.0);

    let row_chunk_elems = PAR_CHUNK_ROWS * n;
    c.par_chunks_mut(row_chunk_elems)
        .enumerate()
        .for_each(|(block_idx, chunk)| {
            let i0 = block_idx * PAR_CHUNK_ROWS;
            let rows_in_chunk = chunk.len() / n;

            for j0 in (0..n).step_by(TILE) {
                let j_end = (j0 + TILE).min(n);
                for k0 in (0..k).step_by(TILE) {
                    let k_end = (k0 + TILE).min(k);
                    for i in 0..rows_in_chunk {
                        let row_idx = i0 + i;
                        for p in k0..k_end {
                            let a_val = a[row_idx * k + p];
                            for j in j0..j_end {
                                chunk[i * n + j] += a_val * b[p * n + j];
                            }
                        }
                    }
                }
            }
        });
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

    #[test]
    fn test_tiled_l2_matches_naive() {
        let n = 300; // Exercises L2 block boundaries
        let a: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..n * n).map(|i| (i % 11) as f32 * 0.1).collect();
        let mut c_naive = vec![0.0f32; n * n];
        let mut c_l2 = vec![0.0f32; n * n];

        naive(&a, &b, &mut c_naive, n, n, n);
        tiled_l2(&a, &b, &mut c_l2, n, n, n);

        for i in 0..n * n {
            assert!(
                (c_naive[i] - c_l2[i]).abs() < 1e-3,
                "mismatch at {}: naive={}, tiled_l2={}",
                i, c_naive[i], c_l2[i]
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

    // ── AVX2 tests (x86_64) ───────────────────────────────────────

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_avx2_2x2() {
        let (a, b, expected) = reference_2x2();
        let mut c = [0.0f32; 4];
        avx2_tiled(&a, &b, &mut c, 2, 2, 2);
        assert_eq!(c, expected);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_avx2_large_matches_naive() {
        let n = 128;
        let a: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..n * n).map(|i| (i % 11) as f32 * 0.1).collect();
        let mut c_naive = vec![0.0f32; n * n];
        let mut c_avx2 = vec![0.0f32; n * n];

        naive(&a, &b, &mut c_naive, n, n, n);
        avx2_tiled(&a, &b, &mut c_avx2, n, n, n);

        for i in 0..n * n {
            assert!(
                (c_naive[i] - c_avx2[i]).abs() < 1e-2,
                "mismatch at {}: naive={}, avx2={}",
                i, c_naive[i], c_avx2[i]
            );
        }
    }

    #[cfg(all(feature = "parallel", target_arch = "aarch64"))]
    #[test]
    fn test_simd_parallel_matches_naive() {
        let n = 128;
        let a: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..n * n).map(|i| (i % 11) as f32 * 0.1).collect();
        let mut c_naive = vec![0.0f32; n * n];
        let mut c_par = vec![0.0f32; n * n];

        naive(&a, &b, &mut c_naive, n, n, n);
        simd_tiled_parallel(&a, &b, &mut c_par, n, n, n);

        for i in 0..n * n {
            assert!(
                (c_naive[i] - c_par[i]).abs() < 1e-2,
                "mismatch at {}: naive={}, simd_par={}",
                i, c_naive[i], c_par[i]
            );
        }
    }

    #[cfg(all(feature = "parallel", target_arch = "x86_64"))]
    #[test]
    fn test_avx2_parallel_matches_naive() {
        let n = 128;
        let a: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..n * n).map(|i| (i % 11) as f32 * 0.1).collect();
        let mut c_naive = vec![0.0f32; n * n];
        let mut c_par = vec![0.0f32; n * n];

        naive(&a, &b, &mut c_naive, n, n, n);
        avx2_tiled_parallel(&a, &b, &mut c_par, n, n, n);

        for i in 0..n * n {
            assert!(
                (c_naive[i] - c_par[i]).abs() < 1e-2,
                "mismatch at {}: naive={}, avx2_par={}",
                i, c_naive[i], c_par[i]
            );
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_tiled_parallel_matches_naive() {
        let n = 128;
        let a: Vec<f32> = (0..n * n).map(|i| (i % 7) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..n * n).map(|i| (i % 11) as f32 * 0.1).collect();
        let mut c_naive = vec![0.0f32; n * n];
        let mut c_par = vec![0.0f32; n * n];

        naive(&a, &b, &mut c_naive, n, n, n);
        tiled_parallel(&a, &b, &mut c_par, n, n, n);

        for i in 0..n * n {
            assert!(
                (c_naive[i] - c_par[i]).abs() < 1e-3,
                "mismatch at {}: naive={}, parallel={}",
                i, c_naive[i], c_par[i]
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
