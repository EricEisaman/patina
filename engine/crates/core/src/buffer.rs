use super::GpuContext;
use std::marker::PhantomData;

/// Typed GPU buffer shared by gfx3d, compute, and dl.
/// Clone is cheap (Arc inside wgpu::Buffer).
pub struct GpuBuf<T: bytemuck::Pod> {
    pub raw: wgpu::Buffer,
    pub len: usize,
    _t: PhantomData<T>,
}

impl<T: bytemuck::Pod> GpuBuf<T> {
    pub fn from_slice(ctx: &GpuContext, data: &[T], usage: wgpu::BufferUsages) -> Self {
        use wgpu::util::DeviceExt;
        let raw = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: usage | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });
        Self { raw, len: data.len(), _t: PhantomData }
    }

    pub fn zeros(ctx: &GpuContext, len: usize, usage: wgpu::BufferUsages) -> Self {
        let bytes = vec![0u8; len * std::mem::size_of::<T>()];
        use wgpu::util::DeviceExt;
        let raw = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &bytes,
            usage: usage | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });
        Self { raw, len, _t: PhantomData }
    }

    pub fn len_bytes(&self) -> u64 { (self.len * std::mem::size_of::<T>()) as u64 }

    pub async fn read(&self, ctx: &GpuContext) -> Vec<T> {
        if self.len == 0 {
            return Vec::new();
        }
        let size = self.len_bytes();
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("patina-staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(&self.raw, 0, &staging, 0, size);
        ctx.queue.submit([enc.finish()]);
        let (tx, rx) = futures_channel::oneshot::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        // Event-driven only, no poll loop, no timeout.
        // Native: PollType::Wait blocks until the map event fires.
        // Wasm: no poll call here. The WebGPU mapAsync JS promise drives
        // the callback via the browser event loop, which resolves the oneshot.
        #[cfg(not(target_arch = "wasm32"))]
        ctx.device.poll(wgpu::PollType::Wait).ok();
        rx.await.expect("map_async cancelled").expect("map failed");
        let out = bytemuck::cast_slice(&staging.slice(..).get_mapped_range()).to_vec();
        staging.unmap();
        out
    }
}
