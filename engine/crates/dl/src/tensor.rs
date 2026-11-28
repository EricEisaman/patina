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
    pub fn zeros(ctx: &GpuContext, rows: u32, cols: u32) -> Self {
        Self { buf: GpuBuf::<f32>::zeros(ctx, (rows * cols) as usize, wgpu::BufferUsages::STORAGE), rows, cols }
    }
    pub fn shape(&self) -> (u32, u32) { (self.rows, self.cols) }
    pub fn len(&self) -> usize { (self.rows * self.cols) as usize }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn matmul(&self, ctx: &GpuContext, k: &Kernels, other: &Tensor2) -> Tensor2 {
        assert_eq!(self.cols, other.rows);
        let out = k.matmul(ctx, &self.buf, self.rows, self.cols, &other.buf, other.cols);
        Tensor2 { buf: out, rows: self.rows, cols: other.cols }
    }
    /// Transpose via one readback + re-upload. Documented as CPU transpose,
    /// not a GPU kernel, for v1.
    pub async fn transpose(&self, ctx: &GpuContext) -> Tensor2 {
        let v = self.buf.read(ctx).await;
        let mut out = vec![0.0f32; v.len()];
        for r in 0..self.rows as usize {
            for c in 0..self.cols as usize {
                out[c * self.rows as usize + r] = v[r * self.cols as usize + c];
            }
        }
        Tensor2::from_vec(ctx, &out, self.cols, self.rows)
    }
    pub async fn read(&self, ctx: &GpuContext) -> Vec<f32> { self.buf.read(ctx).await }
    pub async fn to_vec(&self, ctx: &GpuContext) -> Vec<f32> { self.read(ctx).await }
}
