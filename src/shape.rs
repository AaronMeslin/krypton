//! Shape and stride utilities for N-dimensional tensors.
//!
//! All tensors use row-major (C-contiguous) layout by default.
//! Strides are measured in element counts, not bytes.

use std::fmt;

/// Error type for shape-related operations.
#[derive(Clone, PartialEq, Eq)]
pub enum ShapeError {
    /// Shapes cannot be broadcast together.
    IncompatibleBroadcast(Vec<usize>, Vec<usize>),
    /// Reshape would change the total number of elements.
    InvalidReshape {
        from_shape: Vec<usize>,
        to_shape: Vec<usize>,
    },
    /// Index out of bounds.
    IndexOutOfBounds {
        index: Vec<usize>,
        shape: Vec<usize>,
    },
    /// Invalid axis for the given tensor.
    InvalidAxis {
        axis: usize,
        ndim: usize,
    },
    /// Matmul shape mismatch.
    MatmulShape {
        a_shape: Vec<usize>,
        b_shape: Vec<usize>,
    },
}

impl fmt::Debug for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShapeError::IncompatibleBroadcast(a, b) => {
                write!(f, "cannot broadcast shapes {:?} and {:?}", a, b)
            }
            ShapeError::InvalidReshape { from_shape, to_shape } => {
                write!(
                    f,
                    "cannot reshape {:?} (numel={}) to {:?}",
                    from_shape,
                    numel(from_shape),
                    to_shape,
                )
            }
            ShapeError::IndexOutOfBounds { index, shape } => {
                write!(f, "index {:?} out of bounds for shape {:?}", index, shape)
            }
            ShapeError::InvalidAxis { axis, ndim } => {
                write!(f, "axis {} out of bounds for tensor with {} dimensions", axis, ndim)
            }
            ShapeError::MatmulShape { a_shape, b_shape } => {
                write!(f, "matmul shape mismatch: {:?} and {:?}", a_shape, b_shape)
            }
        }
    }
}

impl fmt::Display for ShapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

impl std::error::Error for ShapeError {}

/// Compute the total number of elements from a shape.
pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Compute row-major (C-contiguous) strides from a shape.
///
/// For shape [2, 3, 4], strides are [12, 4, 1]:
///   - moving along axis 0 jumps 3*4 = 12 elements
///   - moving along axis 1 jumps 4 elements
///   - moving along axis 2 jumps 1 element
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return vec![];
    }
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Compute the broadcast shape of two shapes using NumPy broadcasting rules.
///
/// Rules:
/// 1. Right-align the shapes, pad the shorter one with 1s on the left.
/// 2. For each dimension, sizes must be equal or one must be 1.
/// 3. Output dimension is the max of the two.
pub fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>, ShapeError> {
    let ndim = a.len().max(b.len());
    let mut result = vec![0usize; ndim];

    for i in 0..ndim {
        // Index from the right
        let da = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
        let db = if i < b.len() { b[b.len() - 1 - i] } else { 1 };

        if da == db {
            result[ndim - 1 - i] = da;
        } else if da == 1 {
            result[ndim - 1 - i] = db;
        } else if db == 1 {
            result[ndim - 1 - i] = da;
        } else {
            return Err(ShapeError::IncompatibleBroadcast(a.to_vec(), b.to_vec()));
        }
    }

    Ok(result)
}

/// Compute broadcast strides: given a tensor's original strides and shape,
/// produce strides for the broadcast output shape.
///
/// Where the original dimension was 1 (and is being broadcast), the stride
/// is set to 0 so the same element is repeated.
pub fn broadcast_strides(
    original_shape: &[usize],
    original_strides: &[usize],
    broadcast_shape: &[usize],
) -> Vec<usize> {
    let ndim = broadcast_shape.len();
    let mut strides = vec![0usize; ndim];
    let offset = ndim - original_shape.len();

    for i in 0..original_shape.len() {
        if original_shape[i] == broadcast_shape[offset + i] {
            strides[offset + i] = original_strides[i];
        } else {
            // original_shape[i] must be 1, stride = 0 (broadcast)
            strides[offset + i] = 0;
        }
    }
    // Leading dimensions (from padding) keep stride = 0

    strides
}

/// Check if the given strides correspond to a contiguous row-major layout.
pub fn is_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    compute_strides(shape) == strides
}

/// Resolve a reshape target that may contain at most one -1 (inferred dimension).
/// The -1 is represented as `usize::MAX` since shape uses usize.
pub fn resolve_reshape(
    current_shape: &[usize],
    target: &[isize],
) -> Result<Vec<usize>, ShapeError> {
    let current_numel = numel(current_shape);
    let mut result = Vec::with_capacity(target.len());
    let mut inferred_idx: Option<usize> = None;
    let mut known_product: usize = 1;

    for (i, &dim) in target.iter().enumerate() {
        if dim == -1 {
            if inferred_idx.is_some() {
                return Err(ShapeError::InvalidReshape {
                    from_shape: current_shape.to_vec(),
                    to_shape: target.iter().map(|&d| d as usize).collect(),
                });
            }
            inferred_idx = Some(i);
            result.push(0); // placeholder
        } else if dim < -1 {
            return Err(ShapeError::InvalidReshape {
                from_shape: current_shape.to_vec(),
                to_shape: target.iter().map(|&d| d as usize).collect(),
            });
        } else {
            let d = dim as usize;
            known_product *= d;
            result.push(d);
        }
    }

    if let Some(idx) = inferred_idx {
        if known_product == 0 || !current_numel.is_multiple_of(known_product) {
            return Err(ShapeError::InvalidReshape {
                from_shape: current_shape.to_vec(),
                to_shape: target.iter().map(|&d| d as usize).collect(),
            });
        }
        result[idx] = current_numel / known_product;
    }

    // Verify total element count matches
    if numel(&result) != current_numel {
        return Err(ShapeError::InvalidReshape {
            from_shape: current_shape.to_vec(),
            to_shape: result,
        });
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_numel() {
        assert_eq!(numel(&[2, 3, 4]), 24);
        assert_eq!(numel(&[]), 1); // scalar
        assert_eq!(numel(&[1]), 1);
        assert_eq!(numel(&[5]), 5);
    }

    #[test]
    fn test_compute_strides() {
        assert_eq!(compute_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(compute_strides(&[3, 5]), vec![5, 1]);
        assert_eq!(compute_strides(&[4]), vec![1]);
        assert_eq!(compute_strides(&[]), Vec::<usize>::new());
    }

    #[test]
    fn test_broadcast_shapes_same() {
        assert_eq!(broadcast_shapes(&[2, 3], &[2, 3]).unwrap(), vec![2, 3]);
    }

    #[test]
    fn test_broadcast_shapes_scalar() {
        assert_eq!(broadcast_shapes(&[2, 3], &[1]).unwrap(), vec![2, 3]);
        assert_eq!(broadcast_shapes(&[1], &[3, 4]).unwrap(), vec![3, 4]);
    }

    #[test]
    fn test_broadcast_shapes_different_ndim() {
        assert_eq!(broadcast_shapes(&[3, 1], &[2, 1, 4]).unwrap(), vec![2, 3, 4]);
        assert_eq!(broadcast_shapes(&[5, 1, 3], &[1, 4, 1]).unwrap(), vec![5, 4, 3]);
    }

    #[test]
    fn test_broadcast_shapes_incompatible() {
        assert!(broadcast_shapes(&[2, 3], &[4, 3]).is_err());
        assert!(broadcast_shapes(&[2], &[3]).is_err());
    }

    #[test]
    fn test_broadcast_strides() {
        // Shape [1, 3] broadcast to [2, 3]: dim 0 stride -> 0
        let strides = broadcast_strides(&[1, 3], &[0, 1], &[2, 3]);
        assert_eq!(strides, vec![0, 1]);

        // Shape [3] broadcast to [2, 3]: leading dim padded with stride 0
        let strides = broadcast_strides(&[3], &[1], &[2, 3]);
        assert_eq!(strides, vec![0, 1]);
    }

    #[test]
    fn test_is_contiguous() {
        assert!(is_contiguous(&[2, 3], &[3, 1]));
        assert!(!is_contiguous(&[3, 2], &[1, 3])); // transposed
    }

    #[test]
    fn test_resolve_reshape() {
        assert_eq!(resolve_reshape(&[2, 3], &[6]).unwrap(), vec![6]);
        assert_eq!(resolve_reshape(&[2, 3], &[3, 2]).unwrap(), vec![3, 2]);
        assert_eq!(resolve_reshape(&[2, 3, 4], &[-1, 4]).unwrap(), vec![6, 4]);
        assert_eq!(resolve_reshape(&[2, 3, 4], &[2, -1]).unwrap(), vec![2, 12]);
    }

    #[test]
    fn test_resolve_reshape_invalid() {
        assert!(resolve_reshape(&[2, 3], &[5]).is_err());
        assert!(resolve_reshape(&[2, 3], &[-1, -1]).is_err());
    }
}
