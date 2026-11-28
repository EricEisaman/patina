//! Deep learning: Burn is the production path.
//! Custom Tensor2 is the shared-buffer / learning path.
//! Burn owns its own wgpu runtime (CubeCL). Do not assume you can hand it
//! your GpuContext device directly. In Burn 0.21, use Device::wgpu() and
//! exchange data via staging buffers, or via burn-wgpu WgpuSetup when your
//! wgpu versions line up (check `cargo tree -p wgpu`).

pub mod mlp;
pub mod tensor;
pub use mlp::Mlp;
pub use tensor::Tensor2;
