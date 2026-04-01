//! Automatic differentiation via reverse-mode (backpropagation).
//!
//! Define-by-run: the computation graph is built as ops execute.
//! Each op stores a backward closure that propagates gradients to its inputs.

#![allow(clippy::type_complexity)]

use crate::shape::ShapeError;
use crate::tensor::Tensor;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

/// A differentiable variable — wraps a Tensor and tracks its gradient and place in the graph.
pub struct Var {
    inner: Rc<RefCell<VarInner>>,
}

struct VarInner {
    data: Tensor,
    grad: Option<Tensor>,
    inputs: Vec<Var>,
    backward_fn: Option<Arc<dyn Fn(&Tensor) -> Vec<Tensor>>>,
}

impl Var {
    /// Create a leaf variable (no inputs, no backward). Requires grad by default.
    pub fn new(data: Tensor) -> Self {
        Var {
            inner: Rc::new(RefCell::new(VarInner {
                data,
                grad: None,
                inputs: vec![],
                backward_fn: None,
            })),
        }
    }

    /// Create a variable from an op, with inputs and a backward closure.
    fn from_op(
        data: Tensor,
        inputs: Vec<Var>,
        backward_fn: impl Fn(&Tensor) -> Vec<Tensor> + 'static,
    ) -> Self {
        Var {
            inner: Rc::new(RefCell::new(VarInner {
                data,
                grad: None,
                inputs,
                backward_fn: Some(Arc::new(backward_fn)),
            })),
        }
    }

    /// Borrow the underlying tensor data.
    pub fn data(&self) -> std::cell::Ref<'_, Tensor> {
        std::cell::Ref::map(self.inner.borrow(), |v| &v.data)
    }

    /// Replace the tensor data (e.g. for SGD weight updates).
    pub fn set_data(&self, data: Tensor) {
        self.inner.borrow_mut().data = data;
    }

    /// Return a clone of the gradient, if computed.
    pub fn grad(&self) -> Option<Tensor> {
        self.inner.borrow().grad.clone()
    }

    /// Run the backward pass, computing gradients for all ancestors.
    pub fn backward(&self) -> Result<(), ShapeError> {
        let shape = self.data().shape().to_vec();
        self.backward_with_grad(&Tensor::ones(shape))
    }

    /// Run backward with an explicit upstream gradient.
    pub fn backward_with_grad(&self, upstream: &Tensor) -> Result<(), ShapeError> {
        let order = self.build_topo_order();
        {
            let mut inner = self.inner.borrow_mut();
            inner.grad = Some(upstream.clone());
        }

        for node in order.into_iter().rev() {
            let (upstream_grad, inputs, backward_fn) = {
                let inner = node.inner.borrow();
                let grad = inner.grad.clone().expect("grad must be set");
                let inputs = inner.inputs.clone();
                let backward_fn = inner.backward_fn.as_ref().map(Arc::clone);
                (grad, inputs, backward_fn)
            };

            if let Some(backward) = backward_fn {
                let input_grads = backward(&upstream_grad);
                for (input, grad) in inputs.into_iter().zip(input_grads) {
                    let mut inner = input.inner.borrow_mut();
                    match &mut inner.grad {
                        Some(existing) => {
                            *existing = existing.add(&grad)?;
                        }
                        None => {
                            inner.grad = Some(grad);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn build_topo_order(&self) -> Vec<Var> {
        let mut visited = std::collections::HashSet::new();
        let mut order = vec![];
        self.visit_topo(&mut visited, &mut order);
        order
    }

    fn visit_topo(
        &self,
        visited: &mut std::collections::HashSet<*const RefCell<VarInner>>,
        order: &mut Vec<Var>,
    ) {
        let ptr = Rc::as_ptr(&self.inner);
        if visited.contains(&ptr) {
            return;
        }
        visited.insert(ptr);
        let inputs: Vec<Var> = self.inner.borrow().inputs.clone();
        for input in &inputs {
            input.visit_topo(visited, order);
        }
        order.push(self.clone());
    }
}

impl Clone for Var {
    fn clone(&self) -> Self {
        Var {
            inner: Rc::clone(&self.inner),
        }
    }
}

impl Var {
    pub fn add(&self, other: &Var) -> Result<Var, ShapeError> {
        let a = self.data();
        let b = other.data();
        let out = a.add(&b)?;
        let self_shape = a.shape().to_vec();
        let other_shape = b.shape().to_vec();
        let self_var = self.clone();
        let other_var = other.clone();
        Ok(Var::from_op(
            out,
            vec![self_var.clone(), other_var.clone()],
            move |upstream| {
                let ga = upstream.reduce_sum_to_shape(&self_shape).unwrap();
                let gb = upstream.reduce_sum_to_shape(&other_shape).unwrap();
                vec![ga, gb]
            },
        ))
    }

    pub fn mul(&self, other: &Var) -> Result<Var, ShapeError> {
        let a = self.data();
        let b = other.data();
        let out = a.mul(&b)?;
        let self_data = self.data().clone();
        let other_data = other.data().clone();
        let self_var = self.clone();
        let other_var = other.clone();
        Ok(Var::from_op(
            out,
            vec![self_var.clone(), other_var.clone()],
            move |upstream| {
                let grad_a = upstream.mul(&other_data).unwrap();
                let grad_b = upstream.mul(&self_data).unwrap();
                vec![grad_a, grad_b]
            },
        ))
    }

    pub fn matmul(&self, other: &Var) -> Result<Var, ShapeError> {
        let a = self.data().clone();
        let b = other.data().clone();
        let out = a.matmul(&b)?;
        Ok(Var::from_op(
            out,
            vec![self.clone(), other.clone()],
            move |upstream| {
                let grad_a = upstream.matmul(&b.t().unwrap()).unwrap();
                let grad_b = a.t().unwrap().matmul(upstream).unwrap();
                vec![grad_a, grad_b]
            },
        ))
    }

    pub fn relu(&self) -> Var {
        let data = self.data();
        let out_data: Vec<f32> = data.iter().map(|x| x.max(0.0)).collect();
        let out = Tensor::new(data.shape().to_vec(), out_data);
        let self_var = self.clone();
        let self_data = self.data().clone();
        Var::from_op(out, vec![self_var], move |upstream| {
            let mask: Vec<f32> = self_data.iter().map(|x| if x > 0.0 { 1.0 } else { 0.0 }).collect();
            let mask_t = Tensor::new(self_data.shape().to_vec(), mask);
            let grad = upstream.mul(&mask_t).unwrap();
            vec![grad]
        })
    }

    pub fn softmax(&self) -> Result<Var, ShapeError> {
        let data = self.data();
        let shape = data.shape();
        if shape.is_empty() {
            return Err(ShapeError::InvalidAxis { axis: 0, ndim: 0 });
        }
        let last_dim = shape[shape.len() - 1];
        let n_rows = shape[0..shape.len() - 1].iter().product::<usize>();

        let mut out_data = Vec::with_capacity(data.numel());
        for i in 0..n_rows {
            let row_start = i * last_dim;
            let row: Vec<f32> = data.iter().skip(row_start).take(last_dim).collect();
            let max_val = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exp_row: Vec<f32> = row.iter().map(|x| (x - max_val).exp()).collect();
            let sum_exp: f32 = exp_row.iter().sum();
            for v in exp_row {
                out_data.push(v / sum_exp);
            }
        }
        let out = Tensor::new(shape.to_vec(), out_data);
        let softmax_out = out.clone();
        let self_var = self.clone();
        Ok(Var::from_op(out, vec![self_var.clone()], move |upstream| {
            let out_data = &softmax_out;
            let shape = out_data.shape();
            let last_dim = shape[shape.len() - 1];
            let n_rows = shape[0..shape.len() - 1].iter().product::<usize>();

            let mut grad_data = Vec::with_capacity(out_data.numel());
            for i in 0..n_rows {
                let start = i * last_dim;
                let softmax_row: Vec<f32> = out_data.iter().skip(start).take(last_dim).collect();
                let upstream_row: Vec<f32> = upstream.iter().skip(start).take(last_dim).collect();
                let sum_term: f32 = softmax_row.iter().zip(&upstream_row).map(|(s, u)| s * u).sum();
                for (s, u) in softmax_row.iter().zip(&upstream_row) {
                    grad_data.push(s * (u - sum_term));
                }
            }
            let grad = Tensor::new(shape.to_vec(), grad_data);
            vec![grad]
        }))
    }

    pub fn cross_entropy_loss(&self, target: &[usize]) -> Result<Var, ShapeError> {
        let data = self.data();
        let shape = data.shape();
        if shape.len() != 2 {
            return Err(ShapeError::MatmulShape {
                a_shape: shape.to_vec(),
                b_shape: vec![],
            });
        }
        let n = shape[0];
        let c = shape[1];
        if target.len() != n {
            return Err(ShapeError::IndexOutOfBounds {
                index: vec![target.len()],
                shape: vec![n],
            });
        }

        let mut softmax_data = Vec::with_capacity(n * c);
        for i in 0..n {
            let row: Vec<f32> = data.iter().skip(i * c).take(c).collect();
            let max_val = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exp_row: Vec<f32> = row.iter().map(|x| (x - max_val).exp()).collect();
            let sum_exp: f32 = exp_row.iter().sum();
            for v in exp_row {
                softmax_data.push(v / sum_exp);
            }
        }
        let softmax = Tensor::new(shape.to_vec(), softmax_data);

        let mut loss = 0.0f32;
        for (i, &t) in target.iter().enumerate() {
            if t >= c {
                return Err(ShapeError::IndexOutOfBounds {
                    index: vec![t],
                    shape: vec![c],
                });
            }
            let p = softmax.as_slice()[i * c + t];
            loss -= p.ln().max(-100.0);
        }
        let loss_tensor = Tensor::scalar(loss);

        let self_var = self.clone();
        let softmax_for_backward = softmax.clone();
        let target_vec = target.to_vec();
        let shape_vec = shape.to_vec();
        Ok(Var::from_op(
            loss_tensor,
            vec![self_var],
            move |_upstream| {
                let mut grad_data = softmax_for_backward.as_slice().to_vec();
                let c = shape_vec[1];
                for (i, &t) in target_vec.iter().enumerate() {
                    grad_data[i * c + t] -= 1.0;
                }
                let grad = Tensor::new(shape_vec.clone(), grad_data);
                vec![grad]
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_grad_check() {
        let a = Var::new(Tensor::scalar(2.0));
        let b = Var::new(Tensor::scalar(3.0));
        let c = a.add(&b).unwrap();
        c.backward().unwrap();
        assert!((a.grad().unwrap().to_vec()[0] - 1.0).abs() < 1e-5);
        assert!((b.grad().unwrap().to_vec()[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_matmul_grad_check() {
        let a = Var::new(Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]));
        let b = Var::new(Tensor::new(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]));
        let c = a.matmul(&b).unwrap();
        c.backward().unwrap();
        let ga = a.grad().unwrap();
        assert!((ga.get(&[0, 0]).unwrap() - 11.0).abs() < 1e-3);
    }
}
