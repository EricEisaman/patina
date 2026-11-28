use crate::GpuContext;

pub fn load_wgsl(ctx: &GpuContext, label: &str, src: &str) -> wgpu::ShaderModule {
    ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    })
}
