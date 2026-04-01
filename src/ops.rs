//! Tensor operations: element-wise (add, mul), reductions (sum), and structural (transpose, reshape).

use crate::shape::{self, ShapeError};
use crate::tensor::Tensor;

// ── Helper: multi-index iteration ──────────────────────────────────

/// Increment a multi-dimensional index in row-major order.
/// Returns false when the index wraps around (iteration complete).
#[inline]
fn increment_index(indices: &mut [usize], shape: &[usize]) -> bool {
    for d in (0..indices.len()).rev() {
        indices[d] += 1;
        if indices[d] < shape[d] {
            return true;
        }
        indices[d] = 0;
    }
    false
}

/// Map a broadcast output index to an input index using broadcast strides.
/// Where broadcast stride is 0, the index is effectively 0 (repeating the element).
#[inline]
fn broadcast_index(
    output_indices: &[usize],
    broadcast_strides: &[usize],
    offset: usize,
) -> usize {
    let mut idx = offset;
    for i in 0..output_indices.len() {
        idx += output_indices[i] * broadcast_strides[i];
    }
    idx
}

// ── Element-wise binary operations ─────────────────────────────────

/// Apply a binary operation element-wise with broadcasting.
fn binary_op(a: &Tensor, b: &Tensor, op: fn(f32, f32) -> f32) -> Result<Tensor, ShapeError> {
    let out_shape = shape::broadcast_shapes(a.shape(), b.shape())?;
    let out_numel = shape::numel(&out_shape);

    let a_strides = shape::broadcast_strides(a.shape(), a.strides(), &out_shape);
    let b_strides = shape::broadcast_strides(b.shape(), b.strides(), &out_shape);

    let mut result_data = Vec::with_capacity(out_numel);
    let mut indices = vec![0usize; out_shape.len()];

    for _ in 0..out_numel {
        let a_val = a.data[broadcast_index(&indices, &a_strides, a.offset)];
        let b_val = b.data[broadcast_index(&indices, &b_strides, b.offset)];
        result_data.push(op(a_val, b_val));
        increment_index(&mut indices, &out_shape);
    }

    Ok(Tensor::new(out_shape, result_data))
}

impl Tensor {
    // ── Element-wise ops ──────────────────────────────────────────

    /// Element-wise addition with broadcasting.
    pub fn add(&self, other: &Tensor) -> Result<Tensor, ShapeError> {
        binary_op(self, other, |a, b| a + b)
    }

    /// Element-wise multiplication (Hadamard product) with broadcasting.
    pub fn mul(&self, other: &Tensor) -> Result<Tensor, ShapeError> {
        binary_op(self, other, |a, b| a * b)
    }

    /// Element-wise subtraction with broadcasting.
    pub fn sub(&self, other: &Tensor) -> Result<Tensor, ShapeError> {
        binary_op(self, other, |a, b| a - b)
    }

    /// Multiply every element by a scalar.
    pub fn scale(&self, scalar: f32) -> Tensor {
        let data: Vec<f32> = self.iter().map(|x| x * scalar).collect();
        Tensor::new(self.shape.clone(), data)
    }

    /// Negate every element.
    pub fn neg(&self) -> Tensor {
        self.scale(-1.0)
    }

    /// Element-wise exp.
    pub fn exp(&self) -> Tensor {
        let data: Vec<f32> = self.iter().map(f32::exp).collect();
        Tensor::new(self.shape().to_vec(), data)
    }

    /// Element-wise natural log.
    pub fn log(&self) -> Tensor {
        let data: Vec<f32> = self.iter().map(|x| x.ln()).collect();
        Tensor::new(self.shape().to_vec(), data)
    }

    // ── Reductions ────────────────────────────────────────────────

    /// Sum all elements, returning a scalar tensor.
    pub fn sum_all(&self) -> Tensor {
        let total: f32 = self.iter().sum();
        Tensor::scalar(total)
    }

    /// Sum along a single axis, reducing that dimension.
    ///
    /// If `keepdim` is true, the reduced axis has size 1 instead of being removed.
    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Result<Tensor, ShapeError> {
        if axis >= self.ndim() {
            return Err(ShapeError::InvalidAxis {
                axis,
                ndim: self.ndim(),
            });
        }

        // Compute output shape
        let mut out_shape: Vec<usize> = self.shape.clone();
        if keepdim {
            out_shape[axis] = 1;
        } else {
            out_shape.remove(axis);
        }
        let out_numel = shape::numel(&out_shape);

        let mut result_data = vec![0.0f32; out_numel];

        // Iterate over all input elements, accumulate into output
        let ndim = self.ndim();
        let mut in_indices = vec![0usize; ndim];
        let in_numel = self.numel();

        for _ in 0..in_numel {
            let val = self.data[self.physical_index_unchecked(&in_indices)];

            // Map input indices to output indices (skip the reduced axis)
            let out_idx = if keepdim {
                let mut oi = in_indices.clone();
                oi[axis] = 0;
                flat_index(&oi, &out_shape)
            } else {
                let mut oi = Vec::with_capacity(ndim - 1);
                for (d, &i) in in_indices.iter().enumerate() {
                    if d != axis {
                        oi.push(i);
                    }
                }
                flat_index(&oi, &out_shape)
            };

            result_data[out_idx] += val;

            increment_index(&mut in_indices, &self.shape);
        }

        Ok(Tensor::new(out_shape, result_data))
    }

    /// Mean of all elements.
    pub fn mean_all(&self) -> Tensor {
        let total: f32 = self.iter().sum();
        Tensor::scalar(total / self.numel() as f32)
    }

    /// Sum over dimensions to match target shape (for broadcast gradient).
    ///
    /// Reduces over axes where self has size > 1 and target has size 1.
    /// Leading dims of self (when ndim > target.ndim) are summed away.
    pub fn reduce_sum_to_shape(&self, target: &[usize]) -> Result<Tensor, ShapeError> {
        let mut t = self.clone();

        // Sum over leading dimensions (self has extra dims)
        while t.ndim() > target.len() {
            t = t.sum_axis(0, false)?;
        }

        if t.ndim() != target.len() {
            return Err(ShapeError::IncompatibleBroadcast(t.shape().to_vec(), target.to_vec()));
        }

        // Sum over axes where target has 1 and self has > 1 (broadcast gradient)
        for (i, &t_dim) in target.iter().enumerate() {
            if t_dim == 1 && t.shape()[i] > 1 {
                t = t.sum_axis(i, true)?;
            }
        }

        Ok(t)
    }

    // ── Structural ops ────────────────────────────────────────────

    /// Transpose two dimensions (swap axes). Returns a view — no data copy.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Tensor, ShapeError> {
        if dim0 >= self.ndim() {
            return Err(ShapeError::InvalidAxis {
                axis: dim0,
                ndim: self.ndim(),
            });
        }
        if dim1 >= self.ndim() {
            return Err(ShapeError::InvalidAxis {
                axis: dim1,
                ndim: self.ndim(),
            });
        }

        let mut new_shape = self.shape.clone();
        let mut new_strides = self.strides.clone();
        new_shape.swap(dim0, dim1);
        new_strides.swap(dim0, dim1);

        Ok(Tensor {
            data: self.data.clone(),
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
        })
    }

    /// Shorthand for 2D matrix transpose.
    pub fn t(&self) -> Result<Tensor, ShapeError> {
        assert_eq!(self.ndim(), 2, "t() is only for 2D tensors, use transpose() for general case");
        self.transpose(0, 1)
    }

    /// Reshape the tensor to a new shape. Supports -1 for dimension inference.
    ///
    /// If the tensor is not contiguous, a contiguous copy is made first.
    pub fn reshape(&self, new_shape: &[isize]) -> Result<Tensor, ShapeError> {
        let resolved = shape::resolve_reshape(&self.shape, new_shape)?;

        if self.is_contiguous() && self.offset == 0 {
            // Can reuse data directly
            let strides = shape::compute_strides(&resolved);
            Ok(Tensor {
                data: self.data.clone(),
                shape: resolved,
                strides,
                offset: 0,
            })
        } else {
            // Need to materialize contiguous data first
            let contiguous = self.to_contiguous();
            let strides = shape::compute_strides(&resolved);
            Ok(Tensor {
                data: contiguous.data,
                shape: resolved,
                strides,
                offset: 0,
            })
        }
    }

    /// Permute dimensions (generalized transpose).
    pub fn permute(&self, axes: &[usize]) -> Result<Tensor, ShapeError> {
        assert_eq!(axes.len(), self.ndim(), "permute axes must have same length as ndim");
        let mut new_shape = vec![0; self.ndim()];
        let mut new_strides = vec![0; self.ndim()];
        for (i, &ax) in axes.iter().enumerate() {
            if ax >= self.ndim() {
                return Err(ShapeError::InvalidAxis {
                    axis: ax,
                    ndim: self.ndim(),
                });
            }
            new_shape[i] = self.shape[ax];
            new_strides[i] = self.strides[ax];
        }
        Ok(Tensor {
            data: self.data.clone(),
            shape: new_shape,
            strides: new_strides,
            offset: self.offset,
        })
    }

    // ── Matrix multiplication ─────────────────────────────────────

    /// Matrix multiplication. A=[M,K] × B=[K,N] → C=[M,N].
    ///
    /// Both tensors must be 2D. Inner dimensions must match.
    /// Non-contiguous inputs are automatically copied to contiguous layout.
    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, ShapeError> {
        if self.ndim() != 2 || other.ndim() != 2 {
            return Err(ShapeError::MatmulShape {
                a_shape: self.shape.clone(),
                b_shape: other.shape.clone(),
            });
        }
        let m = self.shape[0];
        let k = self.shape[1];
        let k2 = other.shape[0];
        let n = other.shape[1];

        if k != k2 {
            return Err(ShapeError::MatmulShape {
                a_shape: self.shape.clone(),
                b_shape: other.shape.clone(),
            });
        }

        // Ensure contiguous layout for kernel
        let a = if self.is_contiguous() { self.clone() } else { self.to_contiguous() };
        let b = if other.is_contiguous() { other.clone() } else { other.to_contiguous() };

        let mut c_data = vec![0.0f32; m * n];
        crate::matmul::matmul_run(a.as_slice(), b.as_slice(), &mut c_data, m, n, k);

        Ok(Tensor::new(vec![m, n], c_data))
    }

    // ── Internal helpers ──────────────────────────────────────────

    #[inline]
    fn physical_index_unchecked(&self, indices: &[usize]) -> usize {
        let mut idx = self.offset;
        for (i, &ix) in indices.iter().enumerate() {
            idx += ix * self.strides[i];
        }
        idx
    }
}

/// Convert a multi-dimensional index to a flat row-major index.
#[inline]
fn flat_index(indices: &[usize], shape: &[usize]) -> usize {
    let mut idx = 0;
    let mut stride = 1;
    for d in (0..indices.len()).rev() {
        idx += indices[d] * stride;
        stride *= shape[d];
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_same_shape() {
        let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let b = Tensor::new(vec![2, 2], vec![10.0, 20.0, 30.0, 40.0]);
        let c = a.add(&b).unwrap();
        assert_eq!(c.to_vec(), vec![11.0, 22.0, 33.0, 44.0]);
    }

    #[test]
    fn test_add_broadcast_scalar() {
        let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = Tensor::new(vec![1], vec![10.0]);
        let c = a.add(&b).unwrap();
        assert_eq!(c.to_vec(), vec![11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
    }

    #[test]
    fn test_add_broadcast_row() {
        let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = Tensor::new(vec![1, 3], vec![10.0, 20.0, 30.0]);
        let c = a.add(&b).unwrap();
        assert_eq!(c.to_vec(), vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
    }

    #[test]
    fn test_mul_same_shape() {
        let a = Tensor::new(vec![3], vec![1.0, 2.0, 3.0]);
        let b = Tensor::new(vec![3], vec![4.0, 5.0, 6.0]);
        let c = a.mul(&b).unwrap();
        assert_eq!(c.to_vec(), vec![4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_sum_all() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let s = t.sum_all();
        assert_eq!(s.to_vec(), vec![21.0]);
    }

    #[test]
    fn test_sum_axis_0() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let s = t.sum_axis(0, false).unwrap();
        assert_eq!(s.shape(), &[3]);
        assert_eq!(s.to_vec(), vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_sum_axis_1() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let s = t.sum_axis(1, false).unwrap();
        assert_eq!(s.shape(), &[2]);
        assert_eq!(s.to_vec(), vec![6.0, 15.0]);
    }

    #[test]
    fn test_sum_axis_keepdim() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let s = t.sum_axis(0, true).unwrap();
        assert_eq!(s.shape(), &[1, 3]);
        assert_eq!(s.to_vec(), vec![5.0, 7.0, 9.0]);
    }

    #[test]
    fn test_transpose_2d() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let tt = t.transpose(0, 1).unwrap();
        assert_eq!(tt.shape(), &[3, 2]);
        assert_eq!(tt.strides(), &[1, 3]); // strides swapped, no data copy
        // Reading in logical order: column-major traversal of original
        assert_eq!(tt.to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn test_transpose_no_copy() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let tt = t.transpose(0, 1).unwrap();
        // Transposed tensor is not contiguous
        assert!(!tt.is_contiguous());
    }

    #[test]
    fn test_reshape() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let r = t.reshape(&[3, 2]).unwrap();
        assert_eq!(r.shape(), &[3, 2]);
        assert_eq!(r.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_reshape_infer() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let r = t.reshape(&[-1, 2]).unwrap();
        assert_eq!(r.shape(), &[3, 2]);
    }

    #[test]
    fn test_reshape_flat() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let r = t.reshape(&[-1]).unwrap();
        assert_eq!(r.shape(), &[6]);
    }

    #[test]
    fn test_scale_neg() {
        let t = Tensor::new(vec![3], vec![1.0, 2.0, 3.0]);
        assert_eq!(t.scale(2.0).to_vec(), vec![2.0, 4.0, 6.0]);
        assert_eq!(t.neg().to_vec(), vec![-1.0, -2.0, -3.0]);
    }

    #[test]
    fn test_permute_3d() {
        // Shape [2, 3, 4] -> permute [2, 0, 1] -> [4, 2, 3]
        let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
        let t = Tensor::new(vec![2, 3, 4], data);
        let p = t.permute(&[2, 0, 1]).unwrap();
        assert_eq!(p.shape(), &[4, 2, 3]);
        // Check a known element: t[1][2][3] = 1*12 + 2*4 + 3 = 23
        // After permute [2,0,1], p[3][1][2] should be 23
        assert_eq!(p.get(&[3, 1, 2]).unwrap(), 23.0);
    }
}
