use patina_core::GpuContext;
use std::sync::{Arc, OnceLock};
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_futures::JsFuture;

// Surface must stay alive for as long as rendering uses it. Dropping it in
// init was a fake init. STATE owns both the surface and the context created
// against it.
static STATE: OnceLock<(wgpu::Surface<'static>, Arc<GpuContext>)> = OnceLock::new();

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn init(canvas_id: &str) -> Result<(), JsValue> {
    if STATE.get().is_some() {
        return Ok(());
    }
    let window = web_sys::window().ok_or("no window")?;
    let document = window.document().ok_or("no document")?;
    let canvas = document
        .get_element_by_id(canvas_id)
        .ok_or("canvas not found")?
        .dyn_into::<web_sys::HtmlCanvasElement>()?;

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone())).map_err(|e| format!("{e:?}"))?;
    let ctx = Arc::new(GpuContext::new(Some(&surface)).await);
    let _ = STATE.set((surface, ctx));
    let _ = JsFuture::from(wasm_bindgen_futures::js_sys::Promise::resolve(&JsValue::UNDEFINED)).await;
    Ok(())
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub async fn gpu_sum(data: Vec<f32>) -> f32 {
    let ctx = match STATE.get() {
        Some((_, ctx)) => ctx.clone(),
        None => Arc::new(GpuContext::new(None).await),
    };
    let kernels = patina_compute::Kernels::new(&ctx);
    let col = patina_compute::Column::from_vec(&ctx, &data);
    col.sum(&ctx, &kernels).await
}
