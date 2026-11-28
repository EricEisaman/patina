#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
}

impl GpuContext {
    pub async fn new(compatible_surface: Option<&wgpu::Surface<'static>>) -> Self {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        Self::from_instance(&instance, compatible_surface).await
    }

    pub async fn from_instance(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'static>>,
    ) -> Self {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface,
                force_fallback_adapter: false,
            })
            .await
            .expect("no adapter found");
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("patina-device"),
                required_features: wgpu::Features::empty(),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
                ..Default::default()
            })
            .await
            .expect("request_device failed");
        Self { device, queue, adapter_info: adapter.get_info(), limits }
    }

    // Blocking constructor is native-only. On wasm there is no blocking wait;
    // callers must await Self::new, which is driven by the browser event loop.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking(compatible_surface: Option<&wgpu::Surface<'static>>) -> Arc<Self> {
        Arc::new(pollster::block_on(Self::new(compatible_surface)))
    }
}
