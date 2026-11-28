//! Deep learning: Burn is the native inference path (forward-only in v1).
//! Web uses the WebGPU-kernel MLP in patina-compute (see patina-web
//! mlp_forward), not Burn. Burn owns its own wgpu/CubeCL runtime, which
//! would be a second WebGPU Instance/Device competing with patina's
//! single GpuContext. Highest WebGPU integrity means one Instance, one
//! Device, one Queue for all web GPU work.
//! Proper training lives in patina-compute train_mlp: forward on GPU,
//! backward + SGD on CPU, cross-entropy. Web exposes it as mlp_train.
//! Custom Tensor2 is the shared-buffer / learning path.
//! Burn owns its own wgpu runtime (CubeCL). Do not assume you can hand it
//! your GpuContext device directly. In Burn 0.21, use Device::wgpu() and
//! exchange data via staging buffers, or via burn-wgpu WgpuSetup when your
//! wgpu versions line up (check `cargo tree -p wgpu`).

pub mod mlp;
pub mod tensor;
pub use mlp::Mlp;
pub use tensor::Tensor2;
