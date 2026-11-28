use patina_core::GpuContext;
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_futures::JsFuture;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn init(canvas_id: &str) -> Result<(), JsValue> {
    let window = web_sys::window().ok_or("no window")?;
    let document = window.document().ok_or("no document")?;
    let canvas = document
        .get_element_by_id(canvas_id)
        .ok_or("canvas not found")?
        .dyn_into::<web_sys::HtmlCanvasElement>()?;

    // wgpu on wasm uses the browser WebGPU API via the `webgpu` feature.
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone())).map_err(|e| format!("{e:?}"))?;
    // Surface needs 'static for GpuContext::new in this scaffold.
    // In production, keep the surface alive in a struct owned by web.
    let _ = surface;
    let _ctx: std::sync::Arc<GpuContext> = std::sync::Arc::new(GpuContext::new(None).await);
    let _ = JsFuture::from(wasm_bindgen_futures::js_sys::Promise::resolve(&JsValue::UNDEFINED)).await;
    Ok(())
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub async fn gpu_sum(data: Vec<f32>) -> f32 {
    let ctx = GpuContext::new(None).await;
    let kernels = patina_compute::Kernels::new(&ctx);
    let col = patina_compute::Column::from_vec(&ctx, &data);
    col.sum(&ctx, &kernels).await
}
