/// Integration tests for Krypton Phase 1: Core Tensor Primitives.
///
/// Tests cover construction, indexing, broadcasting, element-wise ops,
/// reductions, transpose, reshape, and edge cases.

use krypton::Tensor;
use krypton::shape;

// ── Construction ──────────────────────────────────────────────────

#[test]
fn test_construction_basic() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(t.shape(), &[2, 3]);
    assert_eq!(t.strides(), &[3, 1]);
    assert_eq!(t.ndim(), 2);
    assert_eq!(t.numel(), 6);
    assert!(t.is_contiguous());
}

#[test]
fn test_construction_3d() {
    let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let t = Tensor::new(vec![2, 3, 4], data);
    assert_eq!(t.shape(), &[2, 3, 4]);
    assert_eq!(t.strides(), &[12, 4, 1]);
    assert_eq!(t.ndim(), 3);
    assert_eq!(t.numel(), 24);
}

#[test]
fn test_zeros_ones_full() {
    let z = Tensor::zeros(vec![3, 3]);
    assert!(z.iter().all(|x| x == 0.0));
    assert_eq!(z.numel(), 9);

    let o = Tensor::ones(vec![2, 4]);
    assert!(o.iter().all(|x| x == 1.0));

    let f = Tensor::full(vec![2, 2], 7.5);
    assert!(f.iter().all(|x| x == 7.5));
}

#[test]
fn test_scalar_tensor() {
    let s = Tensor::scalar(42.0);
    assert_eq!(s.shape(), &[]);
    assert_eq!(s.strides(), &[]);
    assert_eq!(s.ndim(), 0);
    assert_eq!(s.numel(), 1);
    assert_eq!(s.to_vec(), vec![42.0]);
}

#[test]
#[should_panic(expected = "data length")]
fn test_construction_wrong_size() {
    Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0]);
}

// ── Indexing ──────────────────────────────────────────────────────

#[test]
fn test_get_set_2d() {
    let mut t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // Row-major layout: [1, 2, 3 | 4, 5, 6]
    assert_eq!(t.get(&[0, 0]).unwrap(), 1.0);
    assert_eq!(t.get(&[0, 1]).unwrap(), 2.0);
    assert_eq!(t.get(&[0, 2]).unwrap(), 3.0);
    assert_eq!(t.get(&[1, 0]).unwrap(), 4.0);
    assert_eq!(t.get(&[1, 1]).unwrap(), 5.0);
    assert_eq!(t.get(&[1, 2]).unwrap(), 6.0);

    t.set(&[1, 1], 99.0).unwrap();
    assert_eq!(t.get(&[1, 1]).unwrap(), 99.0);
}

#[test]
fn test_get_set_3d() {
    let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let t = Tensor::new(vec![2, 3, 4], data);

    // t[1][2][3] = 1*12 + 2*4 + 3 = 23
    assert_eq!(t.get(&[1, 2, 3]).unwrap(), 23.0);
    // t[0][0][0] = 0
    assert_eq!(t.get(&[0, 0, 0]).unwrap(), 0.0);
    // t[0][2][3] = 0 + 8 + 3 = 11
    assert_eq!(t.get(&[0, 2, 3]).unwrap(), 11.0);
}

#[test]
fn test_index_out_of_bounds() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!(t.get(&[2, 0]).is_err());
    assert!(t.get(&[0, 3]).is_err());
    assert!(t.get(&[0]).is_err()); // wrong number of dimensions
    assert!(t.get(&[0, 0, 0]).is_err()); // too many dimensions
}

// ── Broadcasting ─────────────────────────────────────────────────

#[test]
fn test_broadcast_shapes_same() {
    let result = shape::broadcast_shapes(&[2, 3], &[2, 3]).unwrap();
    assert_eq!(result, vec![2, 3]);
}

#[test]
fn test_broadcast_shapes_scalar_like() {
    let result = shape::broadcast_shapes(&[3, 4], &[1]).unwrap();
    assert_eq!(result, vec![3, 4]);
}

#[test]
fn test_broadcast_shapes_row_col() {
    // [4, 1] + [1, 3] -> [4, 3]
    let result = shape::broadcast_shapes(&[4, 1], &[1, 3]).unwrap();
    assert_eq!(result, vec![4, 3]);
}

#[test]
fn test_broadcast_shapes_different_ndim() {
    // [3] + [2, 3] -> [2, 3]
    let result = shape::broadcast_shapes(&[3], &[2, 3]).unwrap();
    assert_eq!(result, vec![2, 3]);

    // [2, 1, 4] + [3, 1] -> [2, 3, 4]
    let result = shape::broadcast_shapes(&[2, 1, 4], &[3, 1]).unwrap();
    assert_eq!(result, vec![2, 3, 4]);
}

#[test]
fn test_broadcast_shapes_incompatible() {
    assert!(shape::broadcast_shapes(&[2, 3], &[4, 3]).is_err());
    assert!(shape::broadcast_shapes(&[2], &[3]).is_err());
    assert!(shape::broadcast_shapes(&[2, 3, 4], &[2, 5, 4]).is_err());
}

// ── Element-wise operations ──────────────────────────────────────

#[test]
fn test_add_same_shape() {
    let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = Tensor::new(vec![2, 2], vec![10.0, 20.0, 30.0, 40.0]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.shape(), &[2, 2]);
    assert_eq!(c.to_vec(), vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn test_add_broadcast_scalar() {
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Tensor::new(vec![1], vec![10.0]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.shape(), &[2, 3]);
    assert_eq!(c.to_vec(), vec![11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
}

#[test]
fn test_add_broadcast_row_vector() {
    // [2, 3] + [1, 3] -> [2, 3]
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Tensor::new(vec![1, 3], vec![10.0, 20.0, 30.0]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.to_vec(), vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
}

#[test]
fn test_add_broadcast_col_vector() {
    // [2, 3] + [2, 1] -> [2, 3]
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Tensor::new(vec![2, 1], vec![10.0, 20.0]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.to_vec(), vec![11.0, 12.0, 13.0, 24.0, 25.0, 26.0]);
}

#[test]
fn test_add_broadcast_outer_product_like() {
    // [4, 1] + [1, 3] -> [4, 3]
    let a = Tensor::new(vec![4, 1], vec![1.0, 2.0, 3.0, 4.0]);
    let b = Tensor::new(vec![1, 3], vec![10.0, 20.0, 30.0]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.shape(), &[4, 3]);
    assert_eq!(
        c.to_vec(),
        vec![
            11.0, 21.0, 31.0,
            12.0, 22.0, 32.0,
            13.0, 23.0, 33.0,
            14.0, 24.0, 34.0,
        ]
    );
}

#[test]
fn test_add_broadcast_different_ndim() {
    // [3] + [2, 3] -> [2, 3]
    let a = Tensor::new(vec![3], vec![100.0, 200.0, 300.0]);
    let b = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.shape(), &[2, 3]);
    assert_eq!(c.to_vec(), vec![101.0, 202.0, 303.0, 104.0, 205.0, 306.0]);
}

#[test]
fn test_mul_element_wise() {
    let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = Tensor::new(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);
    let c = a.mul(&b).unwrap();
    assert_eq!(c.to_vec(), vec![5.0, 12.0, 21.0, 32.0]);
}

#[test]
fn test_mul_broadcast() {
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Tensor::new(vec![1], vec![2.0]);
    let c = a.mul(&b).unwrap();
    assert_eq!(c.to_vec(), vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);
}

#[test]
fn test_sub() {
    let a = Tensor::new(vec![3], vec![10.0, 20.0, 30.0]);
    let b = Tensor::new(vec![3], vec![1.0, 2.0, 3.0]);
    let c = a.sub(&b).unwrap();
    assert_eq!(c.to_vec(), vec![9.0, 18.0, 27.0]);
}

#[test]
fn test_scale_and_neg() {
    let t = Tensor::new(vec![3], vec![1.0, -2.0, 3.0]);
    assert_eq!(t.scale(3.0).to_vec(), vec![3.0, -6.0, 9.0]);
    assert_eq!(t.neg().to_vec(), vec![-1.0, 2.0, -3.0]);
}

// ── Reductions ───────────────────────────────────────────────────

#[test]
fn test_sum_all() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let s = t.sum_all();
    assert_eq!(s.shape(), &[]);
    assert_eq!(s.to_vec(), vec![21.0]);
}

#[test]
fn test_sum_axis_2d() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // Sum along rows (axis 0): [5, 7, 9]
    let s0 = t.sum_axis(0, false).unwrap();
    assert_eq!(s0.shape(), &[3]);
    assert_eq!(s0.to_vec(), vec![5.0, 7.0, 9.0]);

    // Sum along columns (axis 1): [6, 15]
    let s1 = t.sum_axis(1, false).unwrap();
    assert_eq!(s1.shape(), &[2]);
    assert_eq!(s1.to_vec(), vec![6.0, 15.0]);
}

#[test]
fn test_sum_axis_keepdim() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let s = t.sum_axis(0, true).unwrap();
    assert_eq!(s.shape(), &[1, 3]);
    assert_eq!(s.to_vec(), vec![5.0, 7.0, 9.0]);

    let s = t.sum_axis(1, true).unwrap();
    assert_eq!(s.shape(), &[2, 1]);
    assert_eq!(s.to_vec(), vec![6.0, 15.0]);
}

#[test]
fn test_sum_axis_3d() {
    // Shape [2, 3, 2]
    let t = Tensor::new(
        vec![2, 3, 2],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    );

    // Sum axis 0: [2, 3, 2] -> [3, 2]
    let s0 = t.sum_axis(0, false).unwrap();
    assert_eq!(s0.shape(), &[3, 2]);
    assert_eq!(s0.to_vec(), vec![8.0, 10.0, 12.0, 14.0, 16.0, 18.0]);

    // Sum axis 2: [2, 3, 2] -> [2, 3]
    let s2 = t.sum_axis(2, false).unwrap();
    assert_eq!(s2.shape(), &[2, 3]);
    assert_eq!(s2.to_vec(), vec![3.0, 7.0, 11.0, 15.0, 19.0, 23.0]);
}

#[test]
fn test_sum_axis_invalid() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!(t.sum_axis(2, false).is_err());
}

#[test]
fn test_mean_all() {
    let t = Tensor::new(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let m = t.mean_all();
    assert_eq!(m.to_vec(), vec![2.5]);
}

// ── Transpose ────────────────────────────────────────────────────

#[test]
fn test_transpose_2d() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let tt = t.transpose(0, 1).unwrap();

    assert_eq!(tt.shape(), &[3, 2]);
    assert_eq!(tt.strides(), &[1, 3]);
    assert!(!tt.is_contiguous());

    // Logical order of transposed: column-major read of original
    // Original: [[1,2,3],[4,5,6]] -> Transposed: [[1,4],[2,5],[3,6]]
    assert_eq!(tt.get(&[0, 0]).unwrap(), 1.0);
    assert_eq!(tt.get(&[0, 1]).unwrap(), 4.0);
    assert_eq!(tt.get(&[1, 0]).unwrap(), 2.0);
    assert_eq!(tt.get(&[1, 1]).unwrap(), 5.0);
    assert_eq!(tt.get(&[2, 0]).unwrap(), 3.0);
    assert_eq!(tt.get(&[2, 1]).unwrap(), 6.0);

    assert_eq!(tt.to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn test_transpose_identity() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let tt = t.transpose(0, 0).unwrap();
    assert_eq!(tt.shape(), t.shape());
    assert_eq!(tt.to_vec(), t.to_vec());
}

#[test]
fn test_transpose_3d() {
    let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let t = Tensor::new(vec![2, 3, 4], data);

    // Swap axes 0 and 2: [2,3,4] -> [4,3,2]
    let tt = t.transpose(0, 2).unwrap();
    assert_eq!(tt.shape(), &[4, 3, 2]);

    // t[1][2][3] = 23 should equal tt[3][2][1]
    assert_eq!(t.get(&[1, 2, 3]).unwrap(), tt.get(&[3, 2, 1]).unwrap());
}

#[test]
fn test_t_shorthand() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let tt = t.t().unwrap();
    assert_eq!(tt.shape(), &[3, 2]);
}

#[test]
fn test_transpose_to_contiguous() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let tt = t.transpose(0, 1).unwrap();
    assert!(!tt.is_contiguous());

    let c = tt.to_contiguous();
    assert!(c.is_contiguous());
    assert_eq!(c.shape(), &[3, 2]);
    assert_eq!(c.to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

// ── Permute ──────────────────────────────────────────────────────

#[test]
fn test_permute_3d() {
    let data: Vec<f32> = (0..24).map(|x| x as f32).collect();
    let t = Tensor::new(vec![2, 3, 4], data);
    let p = t.permute(&[2, 0, 1]).unwrap();
    assert_eq!(p.shape(), &[4, 2, 3]);

    // Verify known element: t[1][2][3] = 23 -> p[3][1][2]
    assert_eq!(p.get(&[3, 1, 2]).unwrap(), 23.0);
}

#[test]
fn test_permute_identity() {
    let t = Tensor::new(vec![2, 3, 4], (0..24).map(|x| x as f32).collect());
    let p = t.permute(&[0, 1, 2]).unwrap();
    assert_eq!(p.to_vec(), t.to_vec());
}

// ── Reshape ──────────────────────────────────────────────────────

#[test]
fn test_reshape_basic() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let r = t.reshape(&[3, 2]).unwrap();
    assert_eq!(r.shape(), &[3, 2]);
    assert_eq!(r.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]); // same data order
}

#[test]
fn test_reshape_flatten() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let r = t.reshape(&[-1]).unwrap();
    assert_eq!(r.shape(), &[6]);
    assert_eq!(r.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn test_reshape_infer_dimension() {
    let t = Tensor::new(vec![2, 3, 4], (0..24).map(|x| x as f32).collect());
    let r = t.reshape(&[-1, 4]).unwrap();
    assert_eq!(r.shape(), &[6, 4]);

    let r = t.reshape(&[2, -1]).unwrap();
    assert_eq!(r.shape(), &[2, 12]);

    let r = t.reshape(&[4, -1, 2]).unwrap();
    assert_eq!(r.shape(), &[4, 3, 2]);
}

#[test]
fn test_reshape_invalid() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!(t.reshape(&[5]).is_err()); // wrong numel
    assert!(t.reshape(&[-1, -1]).is_err()); // two inferred dims
}

#[test]
fn test_reshape_after_transpose() {
    // Transposed tensor is not contiguous — reshape should still work
    // by materializing a contiguous copy first.
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let tt = t.transpose(0, 1).unwrap();
    assert!(!tt.is_contiguous());

    let r = tt.reshape(&[6]).unwrap();
    assert_eq!(r.shape(), &[6]);
    // Transposed logical order: 1, 4, 2, 5, 3, 6
    assert_eq!(r.to_vec(), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

// ── Display ──────────────────────────────────────────────────────

#[test]
fn test_display_1d() {
    let t = Tensor::new(vec![3], vec![1.0, 2.0, 3.0]);
    let s = format!("{}", t);
    assert_eq!(s, "[1.0, 2.0, 3.0]");
}

#[test]
fn test_display_2d() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let s = format!("{}", t);
    assert_eq!(s, "[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]");
}

#[test]
fn test_display_scalar() {
    let s = Tensor::scalar(42.0);
    assert_eq!(format!("{}", s), "42.0");

    let s = Tensor::scalar(3.14);
    assert_eq!(format!("{}", s), "3.1400");
}

// ── Edge cases ───────────────────────────────────────────────────

#[test]
fn test_1_element_tensor() {
    let t = Tensor::new(vec![1, 1, 1], vec![42.0]);
    assert_eq!(t.ndim(), 3);
    assert_eq!(t.numel(), 1);
    assert_eq!(t.get(&[0, 0, 0]).unwrap(), 42.0);
}

#[test]
fn test_4d_tensor() {
    let data: Vec<f32> = (0..120).map(|x| x as f32).collect();
    let t = Tensor::new(vec![2, 3, 4, 5], data);
    assert_eq!(t.ndim(), 4);
    assert_eq!(t.numel(), 120);
    assert_eq!(t.strides(), &[60, 20, 5, 1]);

    // t[1][2][3][4] = 1*60 + 2*20 + 3*5 + 4 = 119
    assert_eq!(t.get(&[1, 2, 3, 4]).unwrap(), 119.0);
}

#[test]
fn test_broadcast_add_high_dimensional() {
    // [2, 1, 3] + [1, 4, 1] -> [2, 4, 3]
    let a = Tensor::new(vec![2, 1, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Tensor::new(vec![1, 4, 1], vec![10.0, 20.0, 30.0, 40.0]);
    let c = a.add(&b).unwrap();
    assert_eq!(c.shape(), &[2, 4, 3]);
    assert_eq!(c.numel(), 24);

    // Check corners
    assert_eq!(c.get(&[0, 0, 0]).unwrap(), 11.0); // 1 + 10
    assert_eq!(c.get(&[0, 1, 0]).unwrap(), 21.0); // 1 + 20
    assert_eq!(c.get(&[1, 3, 2]).unwrap(), 46.0); // 6 + 40
}

#[test]
fn test_operations_preserve_data() {
    // Ensure operations don't modify input tensors
    let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = Tensor::new(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);
    let _c = a.add(&b).unwrap();
    assert_eq!(a.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(b.to_vec(), vec![5.0, 6.0, 7.0, 8.0]);
}

#[test]
fn test_iterator_exact_size() {
    let t = Tensor::new(vec![3, 4], (0..12).map(|x| x as f32).collect());
    let iter = t.iter();
    assert_eq!(iter.len(), 12);
}

#[test]
fn test_as_slice() {
    let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(t.as_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}
