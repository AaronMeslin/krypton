//! MNIST training pipeline: proves matmul optimizations improve real ML training.
//!
//! Run: cargo run --bin mnist_train --features mnist,parallel
//!
//! With mnist's download feature, MNIST is fetched automatically to ./data/

use krypton::autograd::Var;
use krypton::matmul::{with_matmul_backend, MatmulBackend};
use krypton::shape::ShapeError;
use krypton::Tensor;
use mnist::{Mnist, MnistBuilder};
use std::time::Instant;

const INPUT: usize = 784;
const HIDDEN: usize = 256;
const OUTPUT: usize = 10;
const BATCH_SIZE: usize = 64;
const EPOCHS: usize = 3;
const LR: f32 = 0.1;

fn load_mnist() -> (Vec<f32>, Vec<u8>, Vec<f32>, Vec<u8>) {
    let Mnist {
        trn_img,
        trn_lbl,
        tst_img,
        tst_lbl,
        ..
    } = MnistBuilder::new()
        .label_format_digit()
        .training_set_length(50_000)
        .validation_set_length(10_000)
        .test_set_length(10_000)
        .download_and_extract()
        .finalize();

    let train_x: Vec<f32> = trn_img.into_iter().map(|x| x as f32 / 255.0).collect();
    let test_x: Vec<f32> = tst_img.into_iter().map(|x| x as f32 / 255.0).collect();

    (train_x, trn_lbl, test_x, tst_lbl)
}

fn xavier_init(shape: &[usize]) -> Vec<f32> {
    let fan_in = shape[0];
    let fan_out = shape[1];
    let scale = (2.0 / (fan_in + fan_out) as f32).sqrt();
    (0..shape.iter().product())
        .map(|_| (rand::random::<f32>() - 0.5) * 2.0 * scale)
        .collect()
}

fn mlp_forward(x: &Var, w1: &Var, w2: &Var) -> Result<Var, ShapeError> {
    let h = x.matmul(w1)?.relu();
    h.matmul(w2)
}

fn accuracy(logits: &Tensor, labels: &[usize]) -> f32 {
    let n = logits.shape()[0];
    let c = logits.shape()[1];
    let mut correct = 0;
    for i in 0..n {
        let row_start = i * c;
        let mut max_idx = 0;
        let mut max_val = f32::NEG_INFINITY;
        for j in 0..c {
            let v = logits.as_slice()[row_start + j];
            if v > max_val {
                max_val = v;
                max_idx = j;
            }
        }
        if max_idx == labels[i] {
            correct += 1;
        }
    }
    correct as f32 / n as f32
}

fn train_epoch(
    train_x: &[f32],
    train_y: &[u8],
    w1: &Var,
    w2: &Var,
) -> Result<(f32, f32), ShapeError> {
    let n_samples = train_x.len() / INPUT;
    let mut total_loss = 0.0;
    let mut total_correct = 0;
    let mut n_batches = 0;

    for start in (0..n_samples).step_by(BATCH_SIZE) {
        let end = (start + BATCH_SIZE).min(n_samples);
        let batch_size = end - start;

        let x_data: Vec<f32> = train_x[start * INPUT..end * INPUT].to_vec();
        let x = Var::new(Tensor::new(vec![batch_size, INPUT], x_data));

        let labels: Vec<usize> = train_y[start..end].iter().map(|&b| b as usize).collect();

        let logits = mlp_forward(&x, w1, w2)?;
        let loss = logits.cross_entropy_loss(&labels)?;

        total_loss += loss.data().to_vec()[0];
        total_correct += (accuracy(&*logits.data(), &labels) * batch_size as f32) as usize;
        n_batches += 1;

        loss.backward()?;

        let g1 = w1.grad().unwrap();
        let g2 = w2.grad().unwrap();
        let w1_new = w1.data().add(&g1.scale(-LR))?;
        let w2_new = w2.data().add(&g2.scale(-LR))?;
        w1.set_data(w1_new);
        w2.set_data(w2_new);
    }

    let avg_loss = total_loss / n_batches as f32;
    let acc = total_correct as f32 / n_samples as f32;
    Ok((avg_loss, acc))
}


fn run_training(
    backend: MatmulBackend,
    train_x: &[f32],
    train_y: &[u8],
    test_x: &[f32],
    test_y: &[u8],
    json_output: bool,
) -> Result<(Vec<f64>, f64, f32), ShapeError> {
    let w1 = Var::new(Tensor::new(
        vec![INPUT, HIDDEN],
        xavier_init(&[INPUT, HIDDEN]),
    ));
    let w2 = Var::new(Tensor::new(
        vec![HIDDEN, OUTPUT],
        xavier_init(&[HIDDEN, OUTPUT]),
    ));

    let mut epoch_times = Vec::with_capacity(EPOCHS);

    let total_start = Instant::now();
    for epoch in 1..=EPOCHS {
        let start = Instant::now();
        let (loss, acc) = with_matmul_backend(backend, || train_epoch(train_x, train_y, &w1, &w2))?;
        let elapsed = start.elapsed().as_secs_f64();
        epoch_times.push(elapsed);
        if !json_output {
            println!(
                "  Epoch {}: loss={:.4}, acc={:.4}, time={:.2}s",
                epoch, loss, acc, elapsed
            );
        }
    }
    let total_time = total_start.elapsed().as_secs_f64();

    let n_test = test_x.len() / INPUT;
    let test_x_tensor = Tensor::new(vec![n_test, INPUT], test_x.to_vec());
    let test_x_var = Var::new(test_x_tensor);
    let final_acc = with_matmul_backend(backend, || {
        let logits = mlp_forward(&test_x_var, &w1, &w2)?;
        let labels: Vec<usize> = test_y.iter().map(|&b| b as usize).collect();
        let logits_data = logits.data().clone();
        Ok(accuracy(&logits_data, &labels))
    })?;

    Ok((epoch_times, total_time, final_acc))
}

fn backend_name(b: MatmulBackend) -> &'static str {
    match b {
        MatmulBackend::Naive => "Naive",
        MatmulBackend::Tiled => "Tiled",
        MatmulBackend::Simd => "SIMD",
        MatmulBackend::SimdPar => "SIMD+Parallel",
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let fast_only = args.iter().any(|a| a == "--fast" || a == "-f");
    let json_output = args.iter().any(|a| a == "--json" || a == "-j");

    if !json_output {
        println!("Loading MNIST...");
    }
    let (train_x, train_y, test_x, test_y) = load_mnist();
    if !json_output {
        println!("Train: {} samples, Test: {} samples\n", train_x.len() / INPUT, test_x.len() / INPUT);
    }

    let backends: Vec<MatmulBackend> = if fast_only {
        vec![MatmulBackend::SimdPar]
    } else {
        vec![
            MatmulBackend::Naive,
            MatmulBackend::Tiled,
            MatmulBackend::Simd,
            MatmulBackend::SimdPar,
        ]
    };

    let mut results: Vec<(MatmulBackend, Vec<f64>, f64, f32)> = vec![];

    for &backend in &backends {
        if !json_output {
            println!("Backend: {}", backend_name(backend));
        }
        let (epoch_times, total_time, final_acc) =
            run_training(backend, &train_x, &train_y, &test_x, &test_y, json_output)?;
        if !json_output {
            println!("  Total time: {:.2}s", total_time);
            println!("  Final accuracy: {:.4}\n", final_acc);
        }
        results.push((backend, epoch_times, total_time, final_acc));
    }

    if json_output {
        let avg_epoch = results[0].1.iter().sum::<f64>() / results[0].1.len() as f64;
        println!(
            r#"{{"total_time_s":{:.2},"epoch_time_avg_s":{:.2},"accuracy":{:.4}}}"#,
            results[0].2,
            avg_epoch,
            results[0].3
        );
    } else {
        println!("{}", "=".repeat(70));
        println!("## Backend        Epoch Time (avg)  Total Time     Accuracy");
        println!("{}", "-".repeat(70));
        for (backend, epoch_times, total_time, acc) in &results {
            let avg_epoch = epoch_times.iter().sum::<f64>() / epoch_times.len() as f64;
            println!(
                "{:<16} {:>10.2}s       {:>8.2}s     {:.4}",
                backend_name(*backend),
                avg_epoch,
                total_time,
                acc
            );
        }
        println!("{}", "=".repeat(70));
    }

    Ok(())
}
