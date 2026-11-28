use patina_compute::Kernels;
use patina_core::{GpuBuf, GpuContext};

/// Minimal custom tensor for the shared-buffer path.
/// buf is row-major MxN f32. Same allocation can feed gfx3d as instance data.
pub struct Tensor2 { pub buf: GpuBuf<f32>, pub rows: u32, pub cols: u32 }

impl Tensor2 {
    pub fn from_vec(ctx: &GpuContext, data: &[f32], rows: u32, cols: u32) -> Self {
        assert_eq!(data.len(), (rows * cols) as usize);
        Self { buf: GpuBuf::from_slice(ctx, data, wgpu::BufferUsages::STORAGE), rows, cols }
    }

    pub fn matmul(&self, ctx: &GpuContext, k: &Kernels, other: &Tensor2) -> Tensor2 {
        assert_eq!(self.cols, other.rows);
        let out = k.matmul(ctx, &self.buf, self.rows, self.cols, &other.buf, other.cols);
        Tensor2 { buf: out, rows: self.rows, cols: other.cols }
    }

    pub async fn read(&self, ctx: &GpuContext) -> Vec<f32> { self.buf.read(ctx).await }
}
