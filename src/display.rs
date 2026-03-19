//! Display and Debug implementations for Tensor.
//!
//! Display: nested bracket format like [[1.0, 2.0], [3.0, 4.0]]
//! Debug: includes shape and stride info

use std::fmt;

use crate::tensor::Tensor;

impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.ndim() == 0 {
            // Scalar
            let val = self.to_vec()[0];
            return format_float(f, val);
        }
        format_recursive(f, self, &mut vec![0; self.ndim()], 0)
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Tensor(shape={:?}, strides={:?}, data={})",
            self.shape, self.strides, self
        )
    }
}

/// Format a single float value compactly.
fn format_float(f: &mut fmt::Formatter<'_>, val: f32) -> fmt::Result {
    if val == val.floor() && val.abs() < 1e6 {
        write!(f, "{:.1}", val)
    } else {
        write!(f, "{:.4}", val)
    }
}

/// Recursively format tensor data as nested brackets.
fn format_recursive(
    f: &mut fmt::Formatter<'_>,
    tensor: &Tensor,
    indices: &mut Vec<usize>,
    dim: usize,
) -> fmt::Result {
    if dim == tensor.ndim() - 1 {
        // Innermost dimension: print values
        write!(f, "[")?;
        for i in 0..tensor.shape()[dim] {
            if i > 0 {
                write!(f, ", ")?;
            }
            indices[dim] = i;
            let val = tensor.get_unchecked(indices);
            format_float(f, val)?;
        }
        write!(f, "]")
    } else {
        write!(f, "[")?;
        for i in 0..tensor.shape()[dim] {
            if i > 0 {
                write!(f, ", ")?;
            }
            indices[dim] = i;
            format_recursive(f, tensor, indices, dim + 1)?;
        }
        write!(f, "]")
    }
}

#[cfg(test)]
mod tests {
    use crate::tensor::Tensor;

    #[test]
    fn test_display_1d() {
        let t = Tensor::new(vec![3], vec![1.0, 2.0, 3.0]);
        assert_eq!(format!("{}", t), "[1.0, 2.0, 3.0]");
    }

    #[test]
    fn test_display_2d() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(format!("{}", t), "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]");
    }

    #[test]
    fn test_display_scalar() {
        let t = Tensor::scalar(42.0);
        assert_eq!(format!("{}", t), "42.0");
    }

    #[test]
    fn test_debug() {
        let t = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
        let debug = format!("{:?}", t);
        assert!(debug.contains("shape=[2, 2]"));
        assert!(debug.contains("strides=[2, 1]"));
    }
}
