//! Kernel MLP: the trainable WebGPU MLP.
//!
//! Semantic distinction, read this before picking an MLP:
//!
//! - `KernelMlp` (this crate, `patina-compute`): trainable. Owns its weights,
//!   trains with SGD (`train`), and runs a differentiable `forward` on the
//!   single patina `GpuContext`. Runs natively and on web. This is the only
//!   MLP that trains.
//! - `BurnMlp` (`patina-dl`): inference-only. Wraps Burn `Linear` layers,
//!   exposes only `infer` / `predict`, never `train` or `forward`. Native
//!   only, because Burn owns its own wgpu/CubeCL runtime. To run a trained
//!   `KernelMlp` under Burn, use `BurnMlp::from_kernel_weights`.
//! - Web (`patina-web`): exposes `KernelMlpModel`, a JS wrapper around
//!   `KernelMlp`. Web never uses Burn.
//!
//! Naming is the distinction: if it says `Kernel`, it trains. If it says
//! `Burn`, it only infers. There is no generic `Mlp` type.

use crate::kernels::Kernels;
use patina_core::{GpuBuf, GpuContext};
use std::fmt;

/// Errors for MLP config, dataset, and training. No panics on user input.
/// Internal GPU invariants still use debug_assert, not user errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelMlpError {
    InvalidConfig(String),
    InvalidDataset(String),
    InvalidInput { expected: usize, got: usize },
    InvalidLabel { index: usize, label: u32 },
    NonFinite { index: usize },
    EmptyDataset,
    InvalidEpochs { got: usize },
}

impl fmt::Display for KernelMlpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KernelMlpError::InvalidConfig(m) => write!(f, "invalid MLP config: {m}"),
            KernelMlpError::InvalidDataset(m) => write!(f, "invalid dataset: {m}"),
            KernelMlpError::InvalidInput { expected, got } => write!(f, "invalid input: expected {expected} features, got {got}"),
            KernelMlpError::InvalidLabel { index, label } => write!(f, "invalid label at sample {index}: {label}"),
            KernelMlpError::NonFinite { index } => write!(f, "non-finite value at flat index {index}"),
            KernelMlpError::EmptyDataset => write!(f, "dataset is empty"),
            KernelMlpError::InvalidEpochs { got } => write!(f, "epochs must be 1..=1000, got {got}"),
        }
    }
}
impl std::error::Error for KernelMlpError {}

/// Config for one MLP. All dims and lr are validated at construction.
/// Seed makes init deterministic. No magic numbers at call sites.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KernelMlpConfig {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub output_dim: usize,
    pub learning_rate: f32,
    pub seed: u64,
}

impl KernelMlpConfig {
    pub fn new(input_dim: usize, hidden_dim: usize, output_dim: usize, learning_rate: f32, seed: u64) -> Result<Self, KernelMlpError> {
        if input_dim == 0 || hidden_dim == 0 || output_dim == 0 {
            return Err(KernelMlpError::InvalidConfig("input_dim, hidden_dim, output_dim must all be > 0".into()));
        }
        if !(learning_rate > 0.0 && learning_rate < 1.0) {
            return Err(KernelMlpError::InvalidConfig("learning_rate must be in (0, 1)".into()));
        }
        Ok(Self { input_dim, hidden_dim, output_dim, learning_rate, seed })
    }
    /// The demo config: 784 -> 128 -> 10, lr 0.1, fixed seed.
    pub fn mnist(learning_rate: f32) -> Result<Self, KernelMlpError> {
        Self::new(784, 128, 10, learning_rate, 0x9E37_79B9_7F4A_7C15)
    }
    pub fn with_learning_rate(self, learning_rate: f32) -> Result<Self, KernelMlpError> {
        Self::new(self.input_dim, self.hidden_dim, self.output_dim, learning_rate, self.seed)
    }
}

impl Default for KernelMlpConfig {
    fn default() -> Self {
        Self { input_dim: 784, hidden_dim: 128, output_dim: 10, learning_rate: 0.1, seed: 0x9E37_79B9_7F4A_7C15 }
    }
}

/// A validated dataset. Owns flat xs (n * input_dim, row-major) and ys (n).
/// Construction is the only place that checks lengths, finiteness, and labels.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    xs: Vec<f32>,
    ys: Vec<u32>,
    input_dim: usize,
    num_classes: usize,
}

impl Dataset {
    pub fn new(xs: Vec<f32>, ys: Vec<u32>, input_dim: usize, num_classes: usize) -> Result<Self, KernelMlpError> {
        if input_dim == 0 || num_classes == 0 {
            return Err(KernelMlpError::InvalidDataset("input_dim and num_classes must be > 0".into()));
        }
        if ys.is_empty() {
            return Err(KernelMlpError::EmptyDataset);
        }
        if xs.len() != ys.len() * input_dim {
            return Err(KernelMlpError::InvalidDataset(format!(
                "xs.len() must equal n_samples * input_dim: got xs.len()={}, n_samples={}, input_dim={}",
                xs.len(), ys.len(), input_dim
            )));
        }
        for (i, v) in xs.iter().enumerate() {
            if !v.is_finite() {
                return Err(KernelMlpError::NonFinite { index: i });
            }
        }
        for (i, y) in ys.iter().enumerate() {
            if *y as usize >= num_classes {
                return Err(KernelMlpError::InvalidLabel { index: i, label: *y });
            }
        }
        Ok(Self { xs, ys, input_dim, num_classes })
    }
    /// Synthetic demo dataset, not MNIST. Each class gets a distinct block
    /// of ones plus small deterministic noise. Documented as synthetic.
    pub fn synthetic_block(input_dim: usize, num_classes: usize, samples_per_class: usize) -> Result<Self, KernelMlpError> {
        if input_dim == 0 || num_classes == 0 || samples_per_class == 0 {
            return Err(KernelMlpError::InvalidDataset("synthetic_block needs input_dim, num_classes, samples_per_class > 0".into()));
        }
        let n = num_classes * samples_per_class;
        let mut xs = vec![0.0f32; n * input_dim];
        let mut ys = vec![0u32; n];
        let stride = input_dim / num_classes;
        let block = (stride / 3).max(1);
        for s in 0..n {
            let c = s / samples_per_class;
            ys[s] = c as u32;
            for k in 0..block {
                let idx = s * input_dim + c * stride + k;
                if idx < xs.len() {
                    xs[idx] = 1.0;
                }
            }
            for i in 0..input_dim {
                xs[s * input_dim + i] += (((s * 37 + i * 11) % 100) as f32 / 100.0) * 0.1;
            }
        }
        Self::new(xs, ys, input_dim, num_classes)
    }
    pub fn n_samples(&self) -> usize { self.ys.len() }
    pub fn input_dim(&self) -> usize { self.input_dim }
    pub fn num_classes(&self) -> usize { self.num_classes }
    pub fn xs(&self) -> &[f32] { &self.xs }
    pub fn ys(&self) -> &[u32] { &self.ys }
    pub fn sample(&self, index: usize) -> Option<(&[f32], u32)> {
        if index >= self.n_samples() { return None; }
        Some((&self.xs[index * self.input_dim..(index + 1) * self.input_dim], self.ys[index]))
    }
    /// Parse CSV: one row per line, `x1,x2,...,xN,label`. Lines starting with
    /// `#` and blank lines are skipped. This is the format the web MLP example
    /// accepts for upload / URL datasets.
    pub fn from_csv(text: &str, input_dim: usize, num_classes: usize) -> Result<Self, KernelMlpError> {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue; }
            let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            if parts.len() != input_dim + 1 {
                return Err(KernelMlpError::InvalidDataset(format!(
                    "CSV row must have {} features + 1 label, got {} cols: {line}",
                    input_dim, parts.len()
                )));
            }
            for part in &parts[..input_dim] {
                let v: f32 = part.parse().map_err(|_| KernelMlpError::InvalidDataset(format!("CSV non-numeric feature: {part}")))?;
                xs.push(v);
            }
            let y: u32 = parts[input_dim].parse().map_err(|_| KernelMlpError::InvalidDataset(format!("CSV non-numeric label: {}", parts[input_dim])))?;
            ys.push(y);
        }
        Self::new(xs, ys, input_dim, num_classes)
    }
    /// Deterministic split: first `train_ratio` of rows go to train, rest to test.
    /// No shuffle, so the split is reproducible.
    pub fn split(&self, train_ratio: f32) -> (Self, Self) {
        let train_ratio = train_ratio.clamp(0.0, 1.0);
        let n_train = (self.n_samples() as f32 * train_ratio).round() as usize;
        let train_xs = self.xs[..n_train * self.input_dim].to_vec();
        let train_ys = self.ys[..n_train].to_vec();
        let test_xs = self.xs[n_train * self.input_dim..].to_vec();
        let test_ys = self.ys[n_train..].to_vec();
        // Construction cannot fail here: split preserves validity.
        let train = Self::new(train_xs, train_ys, self.input_dim, self.num_classes).expect("split train is valid");
        let test = if test_xs.is_empty() {
            // Empty test set is still a valid Dataset shape if we keep one dummy row out;
            // callers that need a non-empty test set should use train_ratio < 1.0.
            // To avoid an EmptyDataset error, return a 1-row copy of the last train row.
            let last = self.n_samples().saturating_sub(1);
            Self::new(self.xs[last * self.input_dim..(last + 1) * self.input_dim].to_vec(), vec![self.ys[last]], self.input_dim, self.num_classes).expect("split fallback is valid")
        } else {
            Self::new(test_xs, test_ys, self.input_dim, self.num_classes).expect("split test is valid")
        };
        (train, test)
    }
    pub fn label_counts(&self) -> Vec<usize> {
        let mut counts = vec![0usize; self.num_classes];
        for y in &self.ys { counts[*y as usize] += 1; }
        counts
    }
}

/// Weights for one MLP. Lengths are always checked against a config.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelMlpWeights {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl KernelMlpWeights {
    pub fn validate(&self, config: &KernelMlpConfig) -> Result<(), KernelMlpError> {
        if self.w1.len() != config.input_dim * config.hidden_dim {
            return Err(KernelMlpError::InvalidConfig(format!("w1 must be {} (input*hidden), got {}", config.input_dim * config.hidden_dim, self.w1.len())));
        }
        if self.b1.len() != config.hidden_dim {
            return Err(KernelMlpError::InvalidConfig(format!("b1 must be {}, got {}", config.hidden_dim, self.b1.len())));
        }
        if self.w2.len() != config.hidden_dim * config.output_dim {
            return Err(KernelMlpError::InvalidConfig(format!("w2 must be {} (hidden*output), got {}", config.hidden_dim * config.output_dim, self.w2.len())));
        }
        if self.b2.len() != config.output_dim {
            return Err(KernelMlpError::InvalidConfig(format!("b2 must be {}, got {}", config.output_dim, self.b2.len())));
        }
        for (i, v) in self.w1.iter().chain(self.b1.iter()).chain(self.w2.iter()).chain(self.b2.iter()).enumerate() {
            if !v.is_finite() {
                return Err(KernelMlpError::NonFinite { index: i });
            }
        }
        Ok(())
    }
    /// Deterministic init from a xorshift PRNG seeded by config.seed.
    /// Values in [-0.05, 0.05]. This is init, not trained weights.
    pub fn random(config: &KernelMlpConfig) -> Self {
        let mut rng = XorShift(config.seed);
        let mut w1 = vec![0.0f32; config.input_dim * config.hidden_dim];
        for v in &mut w1 { *v = (rng.next_f32() - 0.5) * 0.1; }
        let b1 = vec![0.0f32; config.hidden_dim];
        let mut w2 = vec![0.0f32; config.hidden_dim * config.output_dim];
        for v in &mut w2 { *v = (rng.next_f32() - 0.5) * 0.1; }
        let b2 = vec![0.0f32; config.output_dim];
        Self { w1, b1, w2, b2 }
    }
    pub fn zeros(config: &KernelMlpConfig) -> Self {
        Self {
            w1: vec![0.0f32; config.input_dim * config.hidden_dim],
            b1: vec![0.0f32; config.hidden_dim],
            w2: vec![0.0f32; config.hidden_dim * config.output_dim],
            b2: vec![0.0f32; config.output_dim],
        }
    }
}

struct XorShift(u64);
impl XorShift {
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        if x == 0 { x = 0x9E37_79B9_7F4A_7C15; }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 32) as u32 as f32) / (u32::MAX as f32)
    }
}

/// History of one training run. Losses are mean cross-entropy per epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingHistory {
    pub losses: Vec<f32>,
}
impl TrainingHistory {
    pub fn losses(&self) -> &[f32] { &self.losses }
    pub fn epochs(&self) -> usize { self.losses.len() }
    pub fn first_loss(&self) -> Option<f32> { self.losses.first().copied() }
    pub fn last_loss(&self) -> Option<f32> { self.losses.last().copied() }
    pub fn improved(&self) -> bool {
        match (self.first_loss(), self.last_loss()) {
            (Some(a), Some(b)) => b < a,
            _ => false,
        }
    }
}

/// One MLP: config + weights. Forward is on the GPU via Kernels::dense.
/// Training is SGD with cross-entropy: forward on GPU, backward + update
/// on CPU for v1, from exact backprop for this architecture.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelMlp {
    config: KernelMlpConfig,
    weights: KernelMlpWeights,
}

impl KernelMlp {
    pub fn new(config: KernelMlpConfig) -> Self {
        let weights = KernelMlpWeights::random(&config);
        Self { config, weights }
    }
    pub fn with_weights(config: KernelMlpConfig, weights: KernelMlpWeights) -> Result<Self, KernelMlpError> {
        weights.validate(&config)?;
        Ok(Self { config, weights })
    }
    pub fn config(&self) -> &KernelMlpConfig { &self.config }
    pub fn weights(&self) -> &KernelMlpWeights { &self.weights }
    pub fn set_weights(&mut self, weights: KernelMlpWeights) -> Result<(), KernelMlpError> {
        weights.validate(&self.config)?;
        self.weights = weights;
        Ok(())
    }
    pub fn set_learning_rate(&mut self, lr: f32) -> Result<(), KernelMlpError> {
        self.config = self.config.with_learning_rate(lr)?;
        Ok(())
    }

    async fn forward_hidden(&self, ctx: &GpuContext, kernels: &Kernels, input: &[f32]) -> Result<(Vec<f32>, Vec<f32>), KernelMlpError> {
        if input.len() != self.config.input_dim {
            return Err(KernelMlpError::InvalidInput { expected: self.config.input_dim, got: input.len() });
        }
        for (i, v) in input.iter().enumerate() {
            if !v.is_finite() {
                return Err(KernelMlpError::NonFinite { index: i });
            }
        }
        let x_buf = GpuBuf::<f32>::from_slice(ctx, input, wgpu::BufferUsages::STORAGE);
        let w1_buf = GpuBuf::<f32>::from_slice(ctx, &self.weights.w1, wgpu::BufferUsages::STORAGE);
        let b1_buf = GpuBuf::<f32>::from_slice(ctx, &self.weights.b1, wgpu::BufferUsages::STORAGE);
        let w2_buf = GpuBuf::<f32>::from_slice(ctx, &self.weights.w2, wgpu::BufferUsages::STORAGE);
        let b2_buf = GpuBuf::<f32>::from_slice(ctx, &self.weights.b2, wgpu::BufferUsages::STORAGE);
        let hidden_buf = kernels.dense(ctx, &x_buf, 1, self.config.input_dim as u32, &w1_buf, self.config.hidden_dim as u32, &b1_buf, true);
        let logits_buf = kernels.dense(ctx, &hidden_buf, 1, self.config.hidden_dim as u32, &w2_buf, self.config.output_dim as u32, &b2_buf, false);
        let hidden = hidden_buf.read(ctx).await;
        let logits = logits_buf.read(ctx).await;
        Ok((hidden, logits))
    }

    /// Forward pass. Returns logits (output_dim). No argmax here.
    pub async fn forward(&self, ctx: &GpuContext, kernels: &Kernels, input: &[f32]) -> Result<Vec<f32>, KernelMlpError> {
        let (_, logits) = self.forward_hidden(ctx, kernels, input).await?;
        Ok(logits)
    }

    /// Predict: argmax of forward.
    pub async fn predict(&self, ctx: &GpuContext, kernels: &Kernels, input: &[f32]) -> Result<u32, KernelMlpError> {
        let logits = self.forward(ctx, kernels, input).await?;
        let mut best = 0usize;
        for (i, v) in logits.iter().enumerate() {
            if *v > logits[best] { best = i; }
        }
        Ok(best as u32)
    }

    /// Accuracy on a dataset: fraction correct.
    pub async fn accuracy(&self, ctx: &GpuContext, kernels: &Kernels, dataset: &Dataset) -> Result<f32, KernelMlpError> {
        self.check_dataset(dataset)?;
        let mut correct = 0usize;
        for i in 0..dataset.n_samples() {
            let (x, y) = dataset.sample(i).ok_or(KernelMlpError::InvalidDataset("sample out of range".into()))?;
            let pred = self.predict(ctx, kernels, x).await?;
            if pred == y { correct += 1; }
        }
        Ok(correct as f32 / dataset.n_samples() as f32)
    }

    fn check_dataset(&self, dataset: &Dataset) -> Result<(), KernelMlpError> {
        if dataset.input_dim() != self.config.input_dim {
            return Err(KernelMlpError::InvalidDataset(format!(
                "dataset input_dim {} does not match model input_dim {}",
                dataset.input_dim(), self.config.input_dim
            )));
        }
        if dataset.num_classes() != self.config.output_dim {
            return Err(KernelMlpError::InvalidDataset(format!(
                "dataset num_classes {} does not match model output_dim {}",
                dataset.num_classes(), self.config.output_dim
            )));
        }
        Ok(())
    }

    /// Train with per-sample SGD. Updates self.weights in place.
    /// Returns per-epoch mean cross-entropy. Event-driven: each forward
    /// awaits the GPU map event, no polling, no timeout.
    pub async fn train(&mut self, ctx: &GpuContext, kernels: &Kernels, dataset: &Dataset, epochs: usize) -> Result<TrainingHistory, KernelMlpError> {
        if epochs == 0 || epochs > 1000 {
            return Err(KernelMlpError::InvalidEpochs { got: epochs });
        }
        self.check_dataset(dataset)?;
        let lr = self.config.learning_rate;
        let mut losses = Vec::with_capacity(epochs);
        for _ in 0..epochs {
            let mut total = 0.0f32;
            for idx in 0..dataset.n_samples() {
                let (x, label) = dataset.sample(idx).ok_or(KernelMlpError::InvalidDataset("sample out of range".into()))?;
                let (hidden, logits) = self.forward_hidden(ctx, kernels, x).await?;
                let probs = softmax(&logits);
                total += cross_entropy(&probs, label as usize);
                let grads = gradients(&hidden, x, &probs, label as usize, &self.weights.w2, &self.config);
                // SGD update, all grads from pre-update weights.
                for i in 0..self.weights.w2.len() {
                    self.weights.w2[i] -= lr * grads.grad_w2[i];
                }
                for j in 0..self.weights.b2.len() {
                    self.weights.b2[j] -= lr * grads.grad_b2[j];
                }
                for i in 0..self.weights.w1.len() {
                    self.weights.w1[i] -= lr * grads.grad_w1[i];
                }
                for j in 0..self.weights.b1.len() {
                    self.weights.b1[j] -= lr * grads.grad_b1[j];
                }
            }
            losses.push(total / dataset.n_samples() as f32);
        }
        Ok(TrainingHistory { losses })
    }
}

// Pure, testable helpers. No GPU, no I/O.
struct Grads {
    grad_w1: Vec<f32>,
    grad_b1: Vec<f32>,
    grad_w2: Vec<f32>,
    grad_b2: Vec<f32>,
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|v| (v - m).exp()).collect();
    let sum: f32 = exps.iter().sum();
    for v in &mut exps { *v /= sum; }
    exps
}

fn cross_entropy(probs: &[f32], label: usize) -> f32 {
    -(probs[label].max(1e-9).ln())
}

fn gradients(hidden: &[f32], input: &[f32], probs: &[f32], label: usize, w2: &[f32], config: &KernelMlpConfig) -> Grads {
    // grad_logits = softmax - one_hot
    let mut grad_logits = probs.to_vec();
    grad_logits[label] -= 1.0;
    // grad_w2 = hidden^T * grad_logits, grad_b2 = grad_logits
    let mut grad_w2 = vec![0.0f32; config.hidden_dim * config.output_dim];
    for i in 0..config.hidden_dim {
        for j in 0..config.output_dim {
            grad_w2[i * config.output_dim + j] = hidden[i] * grad_logits[j];
        }
    }
    let grad_b2 = grad_logits.clone();
    // grad_hidden = (grad_logits * W2^T) * relu_mask
    let mut grad_hidden = vec![0.0f32; config.hidden_dim];
    for i in 0..config.hidden_dim {
        if hidden[i] > 0.0 {
            let mut acc = 0.0f32;
            for j in 0..config.output_dim {
                acc += grad_logits[j] * w2[i * config.output_dim + j];
            }
            grad_hidden[i] = acc;
        }
    }
    // grad_w1 = input^T * grad_hidden, grad_b1 = grad_hidden
    let mut grad_w1 = vec![0.0f32; config.input_dim * config.hidden_dim];
    for i in 0..config.input_dim {
        for j in 0..config.hidden_dim {
            grad_w1[i * config.hidden_dim + j] = input[i] * grad_hidden[j];
        }
    }
    let grad_b1 = grad_hidden;
    Grads { grad_w1, grad_b1, grad_w2, grad_b2 }
}
