# API Reference

## Constructors

```rust
Tensor::new(shape: Vec<usize>, data: Vec<f32>) -> Tensor
Tensor::zeros(shape: Vec<usize>) -> Tensor
Tensor::ones(shape: Vec<usize>) -> Tensor
Tensor::full(shape: Vec<usize>, value: f32) -> Tensor
Tensor::scalar(value: f32) -> Tensor
```

`new` panics if `data.len() != product(shape)`.

## Accessors

```rust
t.shape() -> &[usize]
t.strides() -> &[usize]
t.ndim() -> usize
t.numel() -> usize
t.is_contiguous() -> bool
```

## Indexing

```rust
t.get(&[usize]) -> Result<f32, ShapeError>
t.set(&[usize], f32) -> Result<(), ShapeError>
t.get_unchecked(&[usize]) -> f32              // no bounds check
t.as_slice() -> &[f32]                        // contiguous tensors
t.as_mut_slice() -> &mut [f32]
```

## Element-wise ops

All binary ops broadcast following NumPy rules.

```rust
a.add(&b) -> Result<Tensor, ShapeError>
a.sub(&b) -> Result<Tensor, ShapeError>
a.mul(&b) -> Result<Tensor, ShapeError>       // Hadamard product
a.scale(f32) -> Tensor
a.neg() -> Tensor
```

## Reductions

```rust
t.sum_all() -> Tensor                                          // scalar
t.sum_axis(axis: usize, keepdim: bool) -> Result<Tensor, ShapeError>
t.mean_all() -> Tensor                                         // scalar
```

## Structural ops

```rust
t.transpose(dim0, dim1) -> Result<Tensor, ShapeError>   // zero-copy
t.t() -> Result<Tensor, ShapeError>                      // 2D shorthand
t.permute(&[usize]) -> Result<Tensor, ShapeError>       // zero-copy
t.reshape(&[isize]) -> Result<Tensor, ShapeError>       // -1 for inference
```

`transpose`, `t`, and `permute` return views (strides change, data doesn't). `reshape` copies only if the source is non-contiguous.

## Iteration

```rust
t.iter() -> TensorIter         // ExactSizeIterator over f32
t.to_vec() -> Vec<f32>
t.to_contiguous() -> Tensor    // materializes contiguous copy if needed
```

## Autograd (Var)

```rust
Var::new(Tensor) -> Var
v.data() -> Ref<Tensor>
v.grad() -> Option<Tensor>
v.backward() -> Result<(), ShapeError>
v.backward_with_grad(&Tensor) -> Result<(), ShapeError>

v.add(&Var) -> Result<Var, ShapeError>
v.mul(&Var) -> Result<Var, ShapeError>
v.matmul(&Var) -> Result<Var, ShapeError>
v.relu() -> Var
v.softmax() -> Result<Var, ShapeError>
v.cross_entropy_loss(&[usize]) -> Result<Var, ShapeError>
```

## Errors

```rust
enum ShapeError {
    IncompatibleBroadcast(Vec<usize>, Vec<usize>),
    InvalidReshape { from_shape, to_shape },
    IndexOutOfBounds { index, shape },
    InvalidAxis { axis, ndim },
}
```
