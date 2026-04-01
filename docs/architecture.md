# Architecture

## Tensor layout

```rust
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    offset: usize,
}
```

Row-major (C-contiguous). Strides in element counts, not bytes.

Shape `[2, 3, 4]` gives strides `[12, 4, 1]`. Element access: `offset + sum(indices[i] * strides[i])`.

## Zero-copy views

`transpose(0, 1)` on a `[2, 3]` tensor swaps strides from `[3, 1]` to `[1, 3]` and shape to `[3, 2]`. No data moves. `permute` generalizes this. `reshape` on a contiguous tensor just recomputes strides; on a non-contiguous tensor it materializes a copy first (same as PyTorch).

The `offset` field supports future slicing — a slice into a larger tensor just adjusts offset and shape without reallocating.

## Broadcasting

NumPy rules: right-align shapes, pad with 1s, dimensions must match or be 1. Implemented by setting stride to 0 on broadcast dimensions — the same physical element gets read repeatedly through stride arithmetic without copying data.

```
[4, 1] + [1, 3] → [4, 3]
[3]    + [2, 3] → [2, 3]
[2, 3] + [4, 3] → error
```

## Error boundaries

Constructors panic on bad input (`Tensor::new` with wrong data length is always a bug). Operations return `Result<Tensor, ShapeError>` for things that can fail at runtime — incompatible broadcast, bad reshape, out-of-bounds index, invalid axis.

## Design decisions

**f32 only, no generics.** Sufficient for MNIST. Avoids trait bounds, `num-traits`, and monomorphization overhead. Would revisit for a production library.

**Row-major.** Matches PyTorch/NumPy defaults. Matmul, autograd, and data loading follow established patterns without surprise transposes.

**Element-count strides, not byte strides.** Only one dtype means the `* sizeof(f32)` multiply on every access is wasted work.

**`offset` instead of sub-slicing.** Sub-slicing `Vec` would need `Rc<Vec<f32>>` or unsafe. Offset keeps ownership simple — each tensor owns its `Vec` — while still enabling free views.

**Flat module layout.** Six files in `src/`, no nesting. Everything is one import away. Appropriate for this project size.

## Autograd

Define-by-run: the computation graph is built as ops execute. `Var` wraps `Tensor` and tracks inputs plus a backward closure. `backward()` topologically sorts the graph and propagates gradients in reverse order. Gradient accumulation handles multi-use nodes (e.g. `x * x`).

Ops with gradients: add, mul, matmul, relu, softmax, cross_entropy_loss. Broadcast add/mul use `reduce_sum_to_shape` for correct gradient reduction.

## Matmul kernels

Progression: naive → tiled (L1) → tiled_l2 (L2 blocking) → SIMD (NEON/AVX2) → SIMD+parallel (rayon). L1 tile 64×64 (~48KB); L2 tile 256×256 for outer blocking. See [benchmarks](benchmarks.md).
