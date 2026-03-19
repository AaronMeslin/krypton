//! Core Tensor struct: N-dimensional array with owned heap data.
//!
//! Layout: row-major (C-contiguous) by default. Strides are in element counts.
//! The `offset` field enables zero-copy views (transpose, slice).

use crate::shape::{self, ShapeError};

/// An N-dimensional tensor of f32 values.
#[derive(Clone)]
pub struct Tensor {
    /// Flat storage for all elements.
    pub(crate) data: Vec<f32>,
    /// Dimensions of the tensor, e.g. [2, 3, 4].
    pub(crate) shape: Vec<usize>,
    /// Strides for each dimension in element counts.
    pub(crate) strides: Vec<usize>,
    /// Offset into `data` where this tensor's view begins.
    pub(crate) offset: usize,
}

impl Tensor {
    // ── Constructors ──────────────────────────────────────────────

    /// Create a tensor from a shape and flat data.
    ///
    /// Panics if `data.len() != product(shape)`.
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
        let expected = shape::numel(&shape);
        assert_eq!(
            data.len(),
            expected,
            "data length {} does not match shape {:?} (expected {})",
            data.len(),
            shape,
            expected,
        );
        let strides = shape::compute_strides(&shape);
        Tensor {
            data,
            shape,
            strides,
            offset: 0,
        }
    }

    /// Create a tensor filled with zeros.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let n = shape::numel(&shape);
        Tensor::new(shape, vec![0.0; n])
    }

    /// Create a tensor filled with ones.
    pub fn ones(shape: Vec<usize>) -> Self {
        let n = shape::numel(&shape);
        Tensor::new(shape, vec![1.0; n])
    }

    /// Create a tensor filled with a constant value.
    pub fn full(shape: Vec<usize>, value: f32) -> Self {
        let n = shape::numel(&shape);
        Tensor::new(shape, vec![value; n])
    }

    /// Create a scalar tensor (0-dimensional).
    pub fn scalar(value: f32) -> Self {
        Tensor::new(vec![], vec![value])
    }

    // ── Accessors ─────────────────────────────────────────────────

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        shape::numel(&self.shape)
    }

    pub fn is_contiguous(&self) -> bool {
        shape::is_contiguous(&self.shape, &self.strides)
    }

    // ── Indexing ──────────────────────────────────────────────────

    /// Compute the flat index into `self.data` for a multi-dimensional index.
    fn physical_index(&self, indices: &[usize]) -> usize {
        debug_assert_eq!(indices.len(), self.shape.len());
        let mut idx = self.offset;
        for (i, &ix) in indices.iter().enumerate() {
            debug_assert!(ix < self.shape[i]);
            idx += ix * self.strides[i];
        }
        idx
    }

    /// Get the value at the given multi-dimensional index.
    pub fn get(&self, indices: &[usize]) -> Result<f32, ShapeError> {
        self.check_bounds(indices)?;
        Ok(self.data[self.physical_index(indices)])
    }

    /// Set the value at the given multi-dimensional index.
    pub fn set(&mut self, indices: &[usize], value: f32) -> Result<(), ShapeError> {
        self.check_bounds(indices)?;
        let idx = self.physical_index(indices);
        self.data[idx] = value;
        Ok(())
    }

    /// Get a value without bounds checking (for hot loops).
    #[inline]
    pub fn get_unchecked(&self, indices: &[usize]) -> f32 {
        self.data[self.physical_index(indices)]
    }

    fn check_bounds(&self, indices: &[usize]) -> Result<(), ShapeError> {
        if indices.len() != self.shape.len() {
            return Err(ShapeError::IndexOutOfBounds {
                index: indices.to_vec(),
                shape: self.shape.clone(),
            });
        }
        for (i, (&idx, &dim)) in indices.iter().zip(self.shape.iter()).enumerate() {
            if idx >= dim {
                let _ = i;
                return Err(ShapeError::IndexOutOfBounds {
                    index: indices.to_vec(),
                    shape: self.shape.clone(),
                });
            }
        }
        Ok(())
    }

    // ── Views and Conversions ─────────────────────────────────────

    /// Return a contiguous copy of this tensor if it isn't already contiguous.
    /// If already contiguous, clones the relevant data slice.
    pub fn to_contiguous(&self) -> Tensor {
        if self.is_contiguous() && self.offset == 0 && self.data.len() == self.numel() {
            return self.clone();
        }
        let n = self.numel();
        let mut data = Vec::with_capacity(n);
        let ndim = self.ndim();
        let mut indices = vec![0usize; ndim];

        for _ in 0..n {
            data.push(self.data[self.physical_index(&indices)]);
            // Increment indices (rightmost dimension first)
            for d in (0..ndim).rev() {
                indices[d] += 1;
                if indices[d] < self.shape[d] {
                    break;
                }
                indices[d] = 0;
            }
        }

        Tensor::new(self.shape.clone(), data)
    }

    /// Borrow the underlying flat data. Only meaningful for contiguous tensors.
    pub fn as_slice(&self) -> &[f32] {
        &self.data[self.offset..self.offset + self.numel()]
    }

    /// Get a mutable reference to underlying data. Only for contiguous tensors
    /// with offset=0 and data.len()==numel().
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        let n = self.numel();
        &mut self.data[self.offset..self.offset + n]
    }

    // ── Iterator ──────────────────────────────────────────────────

    /// Iterate over all elements in logical (row-major) order.
    pub fn iter(&self) -> TensorIter<'_> {
        TensorIter {
            tensor: self,
            indices: vec![0; self.ndim()],
            remaining: self.numel(),
        }
    }

    /// Collect all elements into a Vec<f32> in logical order.
    pub fn to_vec(&self) -> Vec<f32> {
        self.iter().collect()
    }
}

/// Iterator over tensor elements in logical (row-major) order.
pub struct TensorIter<'a> {
    tensor: &'a Tensor,
    indices: Vec<usize>,
    remaining: usize,
}

impl<'a> Iterator for TensorIter<'a> {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if self.remaining == 0 {
            return None;
        }
        let val = self.tensor.data[self.tensor.physical_index(&self.indices)];
        self.remaining -= 1;

        // Advance indices
        if self.remaining > 0 {
            let ndim = self.tensor.ndim();
            for d in (0..ndim).rev() {
                self.indices[d] += 1;
                if self.indices[d] < self.tensor.shape[d] {
                    break;
                }
                self.indices[d] = 0;
            }
        }

        Some(val)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<'a> ExactSizeIterator for TensorIter<'a> {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_and_accessors() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.strides(), &[3, 1]);
        assert_eq!(t.ndim(), 2);
        assert_eq!(t.numel(), 6);
        assert!(t.is_contiguous());
    }

    #[test]
    fn test_zeros_ones() {
        let z = Tensor::zeros(vec![2, 2]);
        assert_eq!(z.to_vec(), vec![0.0; 4]);

        let o = Tensor::ones(vec![3]);
        assert_eq!(o.to_vec(), vec![1.0; 3]);
    }

    #[test]
    fn test_get_set() {
        let mut t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(t.get(&[0, 0]).unwrap(), 1.0);
        assert_eq!(t.get(&[0, 2]).unwrap(), 3.0);
        assert_eq!(t.get(&[1, 0]).unwrap(), 4.0);
        assert_eq!(t.get(&[1, 2]).unwrap(), 6.0);

        t.set(&[1, 1], 99.0).unwrap();
        assert_eq!(t.get(&[1, 1]).unwrap(), 99.0);
    }

    #[test]
    fn test_get_out_of_bounds() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert!(t.get(&[2, 0]).is_err());
        assert!(t.get(&[0, 3]).is_err());
        assert!(t.get(&[0]).is_err()); // wrong ndim
    }

    #[test]
    fn test_scalar() {
        let s = Tensor::scalar(3.14);
        assert_eq!(s.shape(), &[]);
        assert_eq!(s.ndim(), 0);
        assert_eq!(s.numel(), 1);
        assert_eq!(s.to_vec(), vec![3.14]);
    }

    #[test]
    fn test_iter() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let collected: Vec<f32> = t.iter().collect();
        assert_eq!(collected, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    #[should_panic(expected = "data length")]
    fn test_new_wrong_size() {
        Tensor::new(vec![2, 3], vec![1.0, 2.0]); // wrong length
    }
}
