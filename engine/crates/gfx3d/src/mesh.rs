use glam::Mat4;
use patina_core::{GpuBuf, GpuContext};

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex { pub pos: [f32; 3], pub normal: [f32; 3], pub uv: [f32; 2] }

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Instance { pub model: [[f32; 4]; 4], pub color: [f32; 4] }

impl Instance {
    /// Identity model. Color is caller-supplied, not a default white.
    pub fn identity(color: [f32; 4]) -> Self {
        Self { model: Mat4::IDENTITY.to_cols_array_2d(), color }
    }
    /// Model matrix in the same column-major layout the mesh shader reads
    /// (`mat4x4` built from four column vectors). Callers pass
    /// `Mat4::to_cols_array_2d()`, never a transposed row-major matrix.
    pub fn with_model(model: [[f32; 4]; 4], color: [f32; 4]) -> Self {
        Self { model, color }
    }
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

    fn vert(pos: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> Vertex {
        Vertex { pos, normal, uv }
    }

    /// One front-facing triangle in the XY plane, normal +Z.
    /// Vertices are CCW when viewed from +Z.
    pub fn triangle(ctx: &GpuContext) -> Self {
        let n = [0.0, 0.0, 1.0];
        let vertices = [
            Self::vert([-0.5, -0.5, 0.0], n, [0.0, 0.0]),
            Self::vert([0.5, -0.5, 0.0], n, [1.0, 0.0]),
            Self::vert([0.0, 0.5, 0.0], n, [0.5, 1.0]),
        ];
        Self::upload(ctx, &vertices, &[0, 1, 2])
    }

    /// Unit quad in the XY plane, normal +Z, two CCW triangles.
    pub fn quad(ctx: &GpuContext) -> Self {
        let n = [0.0, 0.0, 1.0];
        let vertices = [
            Self::vert([-0.5, -0.5, 0.0], n, [0.0, 0.0]),
            Self::vert([0.5, -0.5, 0.0], n, [1.0, 0.0]),
            Self::vert([0.5, 0.5, 0.0], n, [1.0, 1.0]),
            Self::vert([-0.5, 0.5, 0.0], n, [0.0, 1.0]),
        ];
        Self::upload(ctx, &vertices, &[0, 1, 2, 0, 2, 3])
    }

    /// Unit cube, side length 1, centered on the origin.
    /// 24 vertices: 4 per face, so each face has its own outward normal
    /// and flat shading is exact. A shared-vertex cube would give
    /// averaged normals and wrong lighting on every edge.
    /// Per face the 4 vertices are ordered CCW when viewed from outside,
    /// with UVs (0,0), (1,0), (1,1), (0,1).
    pub fn cube(ctx: &GpuContext) -> Self {
        // (face normal, 4 corner positions in CCW order from outside)
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            // +Z front
            ([0.0, 0.0, 1.0], [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]]),
            // -Z back
            ([0.0, 0.0, -1.0], [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]]),
            // +X right
            ([1.0, 0.0, 0.0], [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]]),
            // -X left
            ([-1.0, 0.0, 0.0], [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]]),
            // +Y top
            ([0.0, 1.0, 0.0], [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]]),
            // -Y bottom
            ([0.0, -1.0, 0.0], [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]]),
        ];
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let mut vertices = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(36);
        for (face, (normal, corners)) in faces.iter().enumerate() {
            let base = (face * 4) as u32;
            for i in 0..4 {
                vertices.push(Self::vert(corners[i], *normal, uvs[i]));
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        Self::upload(ctx, &vertices, &indices)
    }
}
