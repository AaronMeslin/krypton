# Krypton

Tensor engine with autodiff, from scratch in Rust. No ndarray, no tch, no burn — just `Vec<f32>` and stride math.

End goal: train a 3-layer MLP on MNIST and benchmark matmul against OpenBLAS.

## Quick start

```bash
cargo build
cargo test     # 86 tests
cargo clippy   # 0 warnings
```

No external dependencies.

## Structure

```
src/
├── lib.rs        re-exports
├── tensor.rs     Tensor struct, constructors, indexing, iteration
├── shape.rs      strides, broadcasting, reshape resolution
├── ops.rs        add, mul, sub, sum, transpose, reshape, permute
└── display.rs    Display/Debug
```

## Docs

- [Architecture & design decisions](docs/architecture.md)
- [API reference](docs/api.md)
