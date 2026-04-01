//! Krypton: A tensor computation engine with automatic differentiation.
//!
//! Built from scratch in Rust — no ML library dependencies.
//! Supports N-dimensional tensors, broadcasting, and high-performance matmul.

pub mod shape;
pub mod tensor;
pub mod ops;
pub mod matmul;
pub mod autograd;
mod display;

// Re-export primary types at crate root for ergonomic usage.
pub use shape::ShapeError;
pub use tensor::Tensor;
pub use autograd::Var;
pub use matmul::{MatmulBackend, with_matmul_backend};
