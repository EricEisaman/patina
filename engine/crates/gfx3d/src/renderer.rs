use crate::{Instance, Mesh};
use patina_core::GpuContext;
use std::sync::Arc;

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct CameraUbo { view_proj: [[f32; 4]; 4], eye: [f32; 4] }

pub struct Renderer {
    pub ctx: Arc<GpuContext>,
    pipeline: wgpu::RenderPipeline,
    camera_buf: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
    depth: wgpu::TextureView,
    depth_format: wgpu::TextureFormat,
    clear_color: wgpu::Color,
    width: u32,
    height: u32,
}

impl Renderer {
    pub fn new(ctx: Arc<GpuContext>, surface_format: wgpu::TextureFormat, width: u32, height: u32) -> Self {
        let shader = ctx.device.create_shader_module(wgpu::include_wgsl!("../shaders/mesh.wgsl"));
        let camera_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera-ubo"),
            size: std::mem::size_of::<CameraUbo>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_bgl = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let camera_bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera-bg"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: camera_buf.as_entire_binding() }],
        });
        let depth_format = wgpu::TextureFormat::Depth24Plus;
        let depth = Self::make_depth(&ctx, depth_format, width, height);
        let layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&camera_bgl],
            push_constant_ranges: &[],
        });
        let pipeline = ctx.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<crate::Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2],
                    },
                    wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Instance>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4],
                    },
                ],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        Self { ctx, pipeline, camera_buf, camera_bg, depth, depth_format, clear_color: wgpu::Color::BLACK, width, height }
    }

    fn make_depth(ctx: &GpuContext, format: wgpu::TextureFormat, w: u32, h: u32) -> wgpu::TextureView {
        let tex = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        tex.create_view(&Default::default())
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 { return; }
        self.width = w; self.height = h;
        self.depth = Self::make_depth(&self.ctx, self.depth_format, w, h);
    }
    pub fn size(&self) -> (u32, u32) { (self.width, self.height) }
    pub fn clear_color(&self) -> wgpu::Color { self.clear_color }
    pub fn set_clear_color(&mut self, color: wgpu::Color) { self.clear_color = color; }

    /// Set camera from a `Camera` struct. Same as `set_camera(cam.view_proj(), cam.eye.into())`.
    pub fn set_camera_from(&self, cam: &crate::Camera) {
        let eye = [cam.eye.x, cam.eye.y, cam.eye.z];
        self.set_camera(cam.view_proj(), eye);
    }
    pub fn set_camera(&self, view_proj: [[f32; 4]; 4], eye: [f32; 3]) {
        let ubo = CameraUbo { view_proj, eye: [eye[0], eye[1], eye[2], 1.0] };
        self.ctx.queue.write_buffer(&self.camera_buf, 0, bytemuck::bytes_of(&ubo));
    }

    pub fn render(&self, target: &wgpu::TextureView, draws: &[(&Mesh, &wgpu::Buffer, u32)]) {
        let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mesh-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(self.clear_color), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            for (mesh, inst_buf, n) in draws {
                pass.set_vertex_buffer(0, mesh.vbuf.slice(..));
                pass.set_vertex_buffer(1, inst_buf.slice(..));
                pass.set_index_buffer(mesh.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..*n);
            }
        }
        self.ctx.queue.submit([enc.finish()]);
    }
}
