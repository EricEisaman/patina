use patina_core::{GpuBuf, GpuContext};

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex { pub pos: [f32; 3], pub normal: [f32; 3], pub uv: [f32; 2] }

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Instance { pub model: [[f32; 4]; 4], pub color: [f32; 4] }

pub struct Mesh {
    pub vbuf: wgpu::Buffer,
    pub ibuf: wgpu::Buffer,
    pub index_count: u32,
}

impl Mesh {
    pub fn upload(ctx: &GpuContext, vertices: &[Vertex], indices: &[u32]) -> Self {
        let v = GpuBuf::<Vertex>::from_slice(ctx, vertices, wgpu::BufferUsages::VERTEX);
        let i = GpuBuf::<u32>::from_slice(ctx, indices, wgpu::BufferUsages::INDEX);
        Self { vbuf: v.raw, ibuf: i.raw, index_count: indices.len() as u32 }
    }
}
