//! Burn MLP: inference-only.
//!
//! Semantic distinction, read this before picking an MLP:
//!
//! - `BurnMlp` (this file, `patina-dl`): inference-only. Exposes only
//!   `infer` / `predict`. Never `train`, never `forward`. Native only,
//!   because Burn owns its own wgpu/CubeCL runtime, a second WebGPU
//!   Instance/Device competing with patina's single `GpuContext`.
//! - `KernelMlp` (`patina-compute`): trainable. Exposes `train` and a
//!   differentiable `forward` on the single patina `GpuContext`. Runs
//!   natively and on web. This is the only MLP that trains.
//! - Web (`patina-web`): exposes `KernelMlpModel`, a JS wrapper around
//!   `KernelMlp`. Web never uses Burn.
//!
//! Naming is the distinction: if it says `Burn`, it only infers.
//! If it says `Kernel`, it trains. There is no generic `Mlp` type.
//!
//! Weight layout: public `BurnWeights` use kernel layout, row-major
//! `[in, out]` (same as `KernelMlpWeights`), so a trained `KernelMlp`
//! transfers without reordering on the caller side. Internally Burn
//! `Linear` stores `[out, in]`, so this file transposes on the way in
//! (`from_weights`) and on the way out (`weights`). The transpose is
//! tested by round-tripping: `from_weights(w).weights() == Ok(w)`.

use burn::module::Param;
use burn::nn::{Linear, LinearConfig, Relu};
use burn::prelude::*;
use burn::tensor::{Shape, TensorData};
use std::fmt;

/// Errors for Burn inference. No training errors exist by design.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BurnInferenceError {
    InvalidConfig(String),
    InvalidInput { expected: usize, got: usize },
    InvalidWeights(String),
    NonFinite { index: usize },
    DataConversion(String),
}

impl fmt::Display for BurnInferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BurnInferenceError::InvalidConfig(m) => write!(f, "invalid BurnMlp config: {m}"),
            BurnInferenceError::InvalidInput { expected, got } => write!(f, "invalid BurnMlp input: expected {expected} features, got {got}"),
            BurnInferenceError::InvalidWeights(m) => write!(f, "invalid BurnMlp weights: {m}"),
            BurnInferenceError::NonFinite { index } => write!(f, "non-finite value at flat index {index}"),
            BurnInferenceError::DataConversion(m) => write!(f, "Burn TensorData conversion failed: {m}"),
        }
    }
}
impl std::error::Error for BurnInferenceError {}

/// Config for one `BurnMlp`. No learning rate: Burn never trains here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BurnMlpConfig {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub output_dim: usize,
}

impl BurnMlpConfig {
    pub fn new(input_dim: usize, hidden_dim: usize, output_dim: usize) -> Result<Self, BurnInferenceError> {
        if input_dim == 0 || hidden_dim == 0 || output_dim == 0 {
            return Err(BurnInferenceError::InvalidConfig("input_dim, hidden_dim, output_dim must all be > 0".into()));
        }
        Ok(Self { input_dim, hidden_dim, output_dim })
    }
    pub fn mnist() -> Self {
        Self { input_dim: 784, hidden_dim: 128, output_dim: 10 }
    }
    pub fn from_kernel_config(config: &patina_compute::KernelMlpConfig) -> Self {
        Self { input_dim: config.input_dim, hidden_dim: config.hidden_dim, output_dim: config.output_dim }
    }
}

impl Default for BurnMlpConfig {
    fn default() -> Self { Self::mnist() }
}

/// Weights for one `BurnMlp`, in kernel layout `[in, out]` row-major.
/// Same layout as `KernelMlpWeights`, so transfer is a clone, not a reorder.
#[derive(Debug, Clone, PartialEq)]
pub struct BurnWeights {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl BurnWeights {
    pub fn validate(&self, config: &BurnMlpConfig) -> Result<(), BurnInferenceError> {
        if self.w1.len() != config.input_dim * config.hidden_dim {
            return Err(BurnInferenceError::InvalidWeights(format!("w1 must be {}, got {}", config.input_dim * config.hidden_dim, self.w1.len())));
        }
        if self.b1.len() != config.hidden_dim {
            return Err(BurnInferenceError::InvalidWeights(format!("b1 must be {}, got {}", config.hidden_dim, self.b1.len())));
        }
        if self.w2.len() != config.hidden_dim * config.output_dim {
            return Err(BurnInferenceError::InvalidWeights(format!("w2 must be {}, got {}", config.hidden_dim * config.output_dim, self.w2.len())));
        }
        if self.b2.len() != config.output_dim {
            return Err(BurnInferenceError::InvalidWeights(format!("b2 must be {}, got {}", config.output_dim, self.b2.len())));
        }
        for (i, v) in self.w1.iter().chain(self.b1.iter()).chain(self.w2.iter()).chain(self.b2.iter()).enumerate() {
            if !v.is_finite() {
                return Err(BurnInferenceError::NonFinite { index: i });
            }
        }
        Ok(())
    }
    pub fn from_kernel_weights(weights: &patina_compute::KernelMlpWeights) -> Self {
        Self { w1: weights.w1.clone(), b1: weights.b1.clone(), w2: weights.w2.clone(), b2: weights.b2.clone() }
    }
    pub fn to_kernel_weights(&self) -> patina_compute::KernelMlpWeights {
        patina_compute::KernelMlpWeights { w1: self.w1.clone(), b1: self.b1.clone(), w2: self.w2.clone(), b2: self.b2.clone() }
    }
}

/// Inference-only Burn MLP:  `input -> Linear -> ReLU -> Linear -> logits`.
/// No `train`, no `forward`, no gradients. `infer` is the only entry point.
#[derive(Module, Debug)]
pub struct BurnMlp<B: Backend> {
    l1: Linear<B>,
    l2: Linear<B>,
    act: Relu,
}

impl<B: Backend> BurnMlp<B> {
    /// New model with Burn's default init. These are init weights, not trained.
    pub fn new(device: &B::Device, config: BurnMlpConfig) -> Self {
        Self {
            l1: LinearConfig::new(config.input_dim, config.hidden_dim).init(device),
            l2: LinearConfig::new(config.hidden_dim, config.output_dim).init(device),
            act: Relu::new(),
        }
    }

    /// Build from explicit weights (kernel layout). Used to load a trained
    /// `KernelMlp` for Burn inference. Transposes to Burn `[out, in]` internally.
    pub fn from_weights(device: &B::Device, config: BurnMlpConfig, weights: BurnWeights) -> Result<Self, BurnInferenceError> {
        weights.validate(&config)?;
        let l1 = linear_from_kernel_weights(device, config.input_dim, config.hidden_dim, &weights.w1, &weights.b1);
        let l2 = linear_from_kernel_weights(device, config.hidden_dim, config.output_dim, &weights.w2, &weights.b2);
        Ok(Self { l1, l2, act: Relu::new() })
    }

    /// Build from a trained `KernelMlp`. This is the canonical bridge:
    /// train on `KernelMlp`, infer on `BurnMlp`.
    pub fn from_kernel_mlp(device: &B::Device, kernel: &patina_compute::KernelMlp) -> Result<Self, BurnInferenceError> {
        let config = BurnMlpConfig::from_kernel_config(kernel.config());
        let weights = BurnWeights::from_kernel_weights(kernel.weights());
        Self::from_weights(device, config, weights)
    }

    /// Config derived from the stored Linear shapes. No stored config field,
    /// so `Module` derive stays clean.
    pub fn config(&self) -> BurnMlpConfig {
        let l1_dims = self.l1.weight.val().dims();
        let l2_dims = self.l2.weight.val().dims();
        BurnMlpConfig { input_dim: l1_dims[1], hidden_dim: l1_dims[0], output_dim: l2_dims[0] }
    }

    /// Current weights, in kernel layout `[in, out]`, for transfer back to `KernelMlp`.
    /// Returns an error if a bias is missing or a TensorData conversion
    /// fails. It never substitutes zeros for a missing bias or an empty
    /// vector for a failed conversion.
    pub fn weights(&self) -> Result<BurnWeights, BurnInferenceError> {
        let cfg = self.config();
        let l1_w_burn = self.l1.weight.val().to_data().convert::<f32>().to_vec().map_err(|e| BurnInferenceError::DataConversion(format!("l1 weight: {e:?}")))?;
        let l1_b = match self.l1.bias.as_ref() {
            Some(b) => b.val().to_data().convert::<f32>().to_vec().map_err(|e| BurnInferenceError::DataConversion(format!("l1 bias: {e:?}")))?,
            None => return Err(BurnInferenceError::InvalidWeights("l1 bias is missing".into())),
        };
        let l2_w_burn = self.l2.weight.val().to_data().convert::<f32>().to_vec().map_err(|e| BurnInferenceError::DataConversion(format!("l2 weight: {e:?}")))?;
        let l2_b = match self.l2.bias.as_ref() {
            Some(b) => b.val().to_data().convert::<f32>().to_vec().map_err(|e| BurnInferenceError::DataConversion(format!("l2 bias: {e:?}")))?,
            None => return Err(BurnInferenceError::InvalidWeights("l2 bias is missing".into())),
        };
        let weights = BurnWeights {
            w1: transpose_out_in_to_in_out(&l1_w_burn, cfg.input_dim, cfg.hidden_dim),
            b1: l1_b,
            w2: transpose_out_in_to_in_out(&l2_w_burn, cfg.hidden_dim, cfg.output_dim),
            b2: l2_b,
        };
        weights.validate(&cfg)?;
        Ok(weights)
    }

    fn forward_tensor(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.l1.forward(x);
        let x = self.act.forward(x);
        self.l2.forward(x)
    }

    /// Infer on one flat input. Returns logits (`output_dim`).
    /// No gradients, no training state, no mutation.
    pub fn infer(&self, device: &B::Device, input: &[f32]) -> Result<Vec<f32>, BurnInferenceError> {
        let cfg = self.config();
        if input.len() != cfg.input_dim {
            return Err(BurnInferenceError::InvalidInput { expected: cfg.input_dim, got: input.len() });
        }
        for (i, v) in input.iter().enumerate() {
            if !v.is_finite() {
                return Err(BurnInferenceError::NonFinite { index: i });
            }
        }
        let data = TensorData::new(input.to_vec(), Shape::new([1, cfg.input_dim]));
        let x = Tensor::<B, 2>::from_data(data, device);
        let logits = self.forward_tensor(x);
        Ok(logits.to_data().convert::<f32>().to_vec().map_err(|e| BurnInferenceError::DataConversion(format!("infer logits: {e:?}")))?)
    }

    /// Infer on a batch. `inputs` is `batch * input_dim` row-major.
    /// Returns `batch * output_dim` logits row-major.
    pub fn infer_batch(&self, device: &B::Device, inputs: &[f32], batch: usize) -> Result<Vec<f32>, BurnInferenceError> {
        let cfg = self.config();
        if batch == 0 {
            return Err(BurnInferenceError::InvalidInput { expected: cfg.input_dim, got: 0 });
        }
        if inputs.len() != batch * cfg.input_dim {
            return Err(BurnInferenceError::InvalidInput { expected: batch * cfg.input_dim, got: inputs.len() });
        }
        for (i, v) in inputs.iter().enumerate() {
            if !v.is_finite() {
                return Err(BurnInferenceError::NonFinite { index: i });
            }
        }
        let data = TensorData::new(inputs.to_vec(), Shape::new([batch, cfg.input_dim]));
        let x = Tensor::<B, 2>::from_data(data, device);
        let logits = self.forward_tensor(x);
        Ok(logits.to_data().convert::<f32>().to_vec().map_err(|e| BurnInferenceError::DataConversion(format!("infer_batch logits: {e:?}")))?)
    }

    /// Predict: argmax of `infer`.
    pub fn predict(&self, device: &B::Device, input: &[f32]) -> Result<u32, BurnInferenceError> {
        let logits = self.infer(device, input)?;
        let mut best = 0usize;
        for (i, v) in logits.iter().enumerate() {
            if *v > logits[best] { best = i; }
        }
        Ok(best as u32)
    }

    /// Accuracy on a batch: fraction of `predict_batch` matching `labels`.
    /// `inputs` is `batch * input_dim` row-major, `labels` is `batch`.
    pub fn accuracy(&self, device: &B::Device, inputs: &[f32], labels: &[u32], batch: usize) -> Result<f32, BurnInferenceError> {
        if labels.len() != batch {
            return Err(BurnInferenceError::InvalidInput { expected: batch, got: labels.len() });
        }
        let preds = self.predict_batch(device, inputs, batch)?;
        let correct = preds.iter().zip(labels.iter()).filter(|(p, y)| p == y).count();
        Ok(correct as f32 / batch as f32)
    }
    /// Predict on a batch. Returns one class per input row.
    pub fn predict_batch(&self, device: &B::Device, inputs: &[f32], batch: usize) -> Result<Vec<u32>, BurnInferenceError> {
        let logits = self.infer_batch(device, inputs, batch)?;
        let cfg = self.config();
        let mut out = Vec::with_capacity(batch);
        for r in 0..batch {
            let row = &logits[r * cfg.output_dim..(r + 1) * cfg.output_dim];
            let mut best = 0usize;
            for (i, v) in row.iter().enumerate() {
                if *v > row[best] { best = i; }
            }
            out.push(best as u32);
        }
        Ok(out)
    }
}

fn linear_from_kernel_weights<B: Backend>(device: &B::Device, in_dim: usize, out_dim: usize, w_kernel_in_out: &[f32], b: &[f32]) -> Linear<B> {
    // Kernel layout [in, out]: w[i * out + j]. Burn layout [out, in]: w[j * in + i].
    let mut w_burn = vec![0.0f32; out_dim * in_dim];
    for i in 0..in_dim {
        for j in 0..out_dim {
            w_burn[j * in_dim + i] = w_kernel_in_out[i * out_dim + j];
        }
    }
    let w_data = TensorData::new(w_burn, Shape::new([out_dim, in_dim]));
    let w = Param::from_tensor(Tensor::<B, 2>::from_data(w_data, device));
    let b_data = TensorData::new(b.to_vec(), Shape::new([out_dim]));
    let bias = Param::from_tensor(Tensor::<B, 1>::from_data(b_data, device));
    Linear { weight: w, bias: Some(bias) }
}

fn transpose_out_in_to_in_out(w_out_in: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut w_in_out = vec![0.0f32; in_dim * out_dim];
    for i in 0..in_dim {
        for j in 0..out_dim {
            w_in_out[i * out_dim + j] = w_out_in[j * in_dim + i];
        }
    }
    w_in_out
}

/// Staging bridge: patina `GpuBuf` -> Burn `Tensor`.
/// Copy via readback in v1. If Burn and patina share one wgpu version and
/// `WgpuSetup` accepts your device, replace this with zero-copy.
/// Use this to feed a `KernelMlp` buffer into `BurnMlp::infer` via a
/// `Tensor`, not to share a device.
pub async fn tensor_from_gpu_buf<B: Backend>(
    ctx: &patina_core::GpuContext,
    buf: &patina_core::GpuBuf<f32>,
    rows: usize,
    cols: usize,
    device: &B::Device,
) -> Tensor<B, 2> {
    let data = buf.read(ctx).await;
    let tensor_data = TensorData::new(data, Shape::new([rows * cols]));
    Tensor::<B, 1>::from_data(tensor_data, device).reshape([rows, cols])
}
