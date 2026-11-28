use patina_core::{GpuBuf, GpuContext};
use crate::Kernels;

/// Arrow-style columnar handle. f32 first, u32 for indices / labels.
/// The buffer is a GpuBuf, so it can be passed to gfx3d or dl without a CPU copy.
pub struct Column { pub buf: GpuBuf<f32> }

impl Column {
    pub fn from_vec(ctx: &GpuContext, v: &[f32]) -> Self {
        Self { buf: GpuBuf::from_slice(ctx, v, wgpu::BufferUsages::STORAGE) }
    }
    pub async fn sum(&self, ctx: &GpuContext, k: &Kernels) -> f32 { k.sum(ctx, &self.buf).await }
    pub async fn mean(&self, ctx: &GpuContext, k: &Kernels) -> f32 {
        if self.buf.len == 0 {
            return 0.0;
        }
        self.sum(ctx, k).await / self.buf.len as f32
    }
    pub fn histogram(&self, ctx: &GpuContext, k: &Kernels, bins: u32, min: f32, max: f32) -> GpuBuf<u32> {
        k.histogram(ctx, &self.buf, bins, min, max)
    }
}
