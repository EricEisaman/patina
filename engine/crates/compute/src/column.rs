use patina_core::{GpuBuf, GpuContext};
use crate::Kernels;

/// Arrow-style columnar handle. f32 first, u32 for indices / labels.
/// The buffer is a `GpuBuf`, so it can be passed to gfx3d or dl without a CPU copy.
pub struct Column { pub buf: GpuBuf<f32> }

impl Column {
    pub fn from_vec(ctx: &GpuContext, v: &[f32]) -> Self {
        Self { buf: GpuBuf::from_slice(ctx, v, wgpu::BufferUsages::STORAGE) }
    }
    pub fn zeros(ctx: &GpuContext, len: usize) -> Self {
        Self { buf: GpuBuf::<f32>::zeros(ctx, len, wgpu::BufferUsages::STORAGE) }
    }
    pub fn len(&self) -> usize { self.buf.len }
    pub fn is_empty(&self) -> bool { self.buf.len == 0 }
    /// One readback. Use for stats / debugging, not per-frame.
    pub async fn to_vec(&self, ctx: &GpuContext) -> Vec<f32> { self.buf.read(ctx).await }
    pub async fn sum(&self, ctx: &GpuContext, k: &Kernels) -> f32 { k.sum(ctx, &self.buf).await }
    pub async fn mean(&self, ctx: &GpuContext, k: &Kernels) -> f32 {
        if self.buf.len == 0 { return 0.0; }
        self.sum(ctx, k).await / self.buf.len as f32
    }
    /// Min / max / variance / std via one readback. GPU reduction for sum
    /// stays on the GPU; these stats are one readback by design.
    pub async fn min(&self, ctx: &GpuContext) -> f32 {
        let v = self.to_vec(ctx).await;
        v.iter().cloned().fold(f32::INFINITY, f32::min)
    }
    pub async fn max(&self, ctx: &GpuContext) -> f32 {
        let v = self.to_vec(ctx).await;
        v.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
    }
    pub async fn variance(&self, ctx: &GpuContext, k: &Kernels) -> f32 {
        if self.buf.len == 0 { return 0.0; }
        let mean = self.mean(ctx, k).await;
        let v = self.to_vec(ctx).await;
        v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / v.len() as f32
    }
    pub async fn std(&self, ctx: &GpuContext, k: &Kernels) -> f32 { self.variance(ctx, k).await.sqrt() }
    pub fn histogram(&self, ctx: &GpuContext, k: &Kernels, bins: u32, min: f32, max: f32) -> GpuBuf<u32> {
        k.histogram(ctx, &self.buf, bins, min, max)
    }
}
