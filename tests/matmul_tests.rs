/// Integration tests for Tensor::matmul() — the public API.

use krypton::Tensor;

#[test]
fn test_matmul_2x2() {
    let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let b = Tensor::new(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]);
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.shape(), &[2, 2]);
    assert_eq!(c.to_vec(), vec![19.0, 22.0, 43.0, 50.0]);
}

#[test]
fn test_matmul_non_square() {
    // [2,3] × [3,4] = [2,4]
    let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Tensor::new(
        vec![3, 4],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    );
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.shape(), &[2, 4]);
    // row 0: [1*1+2*5+3*9, 1*2+2*6+3*10, 1*3+2*7+3*11, 1*4+2*8+3*12] = [38, 44, 50, 56]
    // row 1: [4*1+5*5+6*9, 4*2+5*6+6*10, 4*3+5*7+6*11, 4*4+5*8+6*12] = [83, 98, 113, 128]
    assert_eq!(c.to_vec(), vec![38.0, 44.0, 50.0, 56.0, 83.0, 98.0, 113.0, 128.0]);
}

#[test]
fn test_matmul_identity() {
    let a = Tensor::new(vec![3, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    let eye = Tensor::new(
        vec![3, 3],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    );
    let c = a.matmul(&eye).unwrap();
    assert_eq!(c.to_vec(), a.to_vec());
}

#[test]
fn test_matmul_with_transposed_input() {
    // Transpose produces a non-contiguous tensor — matmul should handle it
    let a = Tensor::new(vec![3, 2], vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let at = a.t().unwrap(); // [2, 3], non-contiguous
    assert!(!at.is_contiguous());

    let b = Tensor::new(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let c = at.matmul(&b).unwrap();
    assert_eq!(c.shape(), &[2, 2]);
    // at = [[1, 2, 3], [4, 5, 6]]
    // c[0,0] = 1*1+2*3+3*5 = 22, c[0,1] = 1*2+2*4+3*6 = 28
    // c[1,0] = 4*1+5*3+6*5 = 49, c[1,1] = 4*2+5*4+6*6 = 64
    assert_eq!(c.to_vec(), vec![22.0, 28.0, 49.0, 64.0]);
}

#[test]
fn test_matmul_shape_mismatch() {
    let a = Tensor::new(vec![2, 3], vec![0.0; 6]);
    let b = Tensor::new(vec![2, 2], vec![0.0; 4]);
    assert!(a.matmul(&b).is_err()); // inner dims 3 != 2
}

#[test]
fn test_matmul_not_2d() {
    let a = Tensor::new(vec![2, 3, 4], vec![0.0; 24]);
    let b = Tensor::new(vec![4, 2], vec![0.0; 8]);
    assert!(a.matmul(&b).is_err()); // a is 3D
}

#[test]
fn test_matmul_vector_matrix() {
    // [1, 3] × [3, 2] = [1, 2]  (row vector × matrix)
    let a = Tensor::new(vec![1, 3], vec![1.0, 2.0, 3.0]);
    let b = Tensor::new(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.shape(), &[1, 2]);
    assert_eq!(c.to_vec(), vec![22.0, 28.0]);
}

#[test]
fn test_matmul_large() {
    // 128×128: smoke test that large matmuls don't crash or produce NaN
    let n = 128;
    let a = Tensor::ones(vec![n, n]);
    let b = Tensor::full(vec![n, n], 2.0);
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.shape(), &[n, n]);
    // Each element should be n * 2.0 = 256.0
    let expected = n as f32 * 2.0;
    for val in c.iter() {
        assert!((val - expected).abs() < 1e-3, "expected {}, got {}", expected, val);
    }
}
