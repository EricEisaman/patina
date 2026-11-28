//! Deep learning: Burn is the native inference-only path.
//!
//! Semantic distinction:
//! - `BurnMlp` (this crate): inference-only. `infer` / `predict` only.
//!   Never `train`, never `forward`. Native only.
//! - `KernelMlp` (`patina-compute`): trainable. `train` + differentiable
//!   `forward` on the single patina `GpuContext`. Natively and on web.
//! - `KernelMlpModel` (`patina-web`): JS wrapper around `KernelMlp`.
//!
//! There is no generic `Mlp` type. If it says `Burn`, it only infers.
//! If it says `Kernel`, it trains.
//!
//! Burn owns its own wgpu runtime (CubeCL). Do not assume you can hand it
//! your `GpuContext` device directly. In Burn 0.21, use `Device::wgpu()` and
//! exchange data via staging buffers (`tensor_from_gpu_buf`), or via
//! burn-wgpu `WgpuSetup` when your wgpu versions line up
//! (check `cargo tree -p wgpu`).

pub mod mlp;
pub mod tensor;
pub use mlp::{BurnInferenceError, BurnMlp, BurnMlpConfig, BurnWeights, tensor_from_gpu_buf};
pub use tensor::Tensor2;
