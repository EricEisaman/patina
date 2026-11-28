use patina_core::{GpuBuf, GpuContext};
use glam::Mat4;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex { pub pos: [f32; 3], pub normal: [f32; 3], pub uv: [f32; 2] }

impl Vertex {
    pub fn new(pos: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> Self { Self { pos, normal, uv } }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Instance { pub model: [[f32; 4]; 4], pub color: [f32; 4] }

impl Instance {
    pub fn identity(color: [f32; 4]) -> Self {
        Self { model: Mat4::IDENTITY.to_cols_array_2d(), color }
    }
    pub fn translated(x: f32, y: f32, z: f32, color: [f32; 4]) -> Self {
        Self { model: Mat4::from_translation(glam::Vec3::new(x, y, z)).to_cols_array_2d(), color }
    }
    pub fn scaled(s: f32, color: [f32; 4]) -> Self {
        Self { model: Mat4::from_scale(glam::Vec3::splat(s)).to_cols_array_2d(), color }
    }
    pub fn with_model(model: [[f32; 4]; 4], color: [f32; 4]) -> Self { Self { model, color } }
    pub fn with_color(mut self, color: [f32; 4]) -> Self { self.color = color; self }
}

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
    /// One triangle in XY, normal +Z. Same triangle the web example draws.
    pub fn triangle(ctx: &GpuContext) -> Self {
        Self::upload(ctx, &[
            Vertex::new([-0.8, -0.7, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
            Vertex::new([0.8, -0.7, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            Vertex::new([0.0, 0.8, 0.0], [0.0, 0.0, 1.0], [0.5, 1.0]),
        ], &[0, 1, 2])
    }
    /// Unit quad in XY, -0.5..0.5, normal +Z, two triangles.
    pub fn quad(ctx: &GpuContext) -> Self {
        Self::upload(ctx, &[
            Vertex::new([-0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
            Vertex::new([0.5, -0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            Vertex::new([0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),
            Vertex::new([-0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
        ], &[0, 1, 2, 0, 2, 3])
    }
    /// Unit cube, -0.5..0.5, 24 vertices (4 per face, correct face normals), 36 indices.
    pub fn cube(ctx: &GpuContext) -> Self {
        let mut verts = Vec::with_capacity(24);
        let mut idx: Vec<u32> = Vec::with_capacity(36);
        // Each face: 4 corners + normal, in CCW order viewed from outside.
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            ([0.0, 0.0, 1.0], [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]]),
            ([0.0, 0.0, -1.0], [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]]),
            ([1.0, 0.0, 0.0], [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]]),
            ([-1.0, 0.0, 0.0], [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]]),
            ([0.0, 1.0, 0.0], [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]]),
            ([0.0, -1.0, 0.0], [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]]),
        ];
        for (n, corners) in faces {
            let base = verts.len() as u32;
            for (i, pos) in corners.iter().enumerate() {
                let uv = match i { 0 => [0.0, 0.0], 1 => [1.0, 0.0], 2 => [1.0, 1.0], _ => [0.0, 1.0] };
                verts.push(Vertex::new(*pos, n, uv));
            }
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Self::upload(ctx, &verts, &idx)
    }
}
