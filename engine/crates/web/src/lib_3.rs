use patina_core::GpuContext;
use std::cell::RefCell;
use std::sync::Arc;
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_futures::JsFuture;

// Surface is not Send / Sync: its WindowHandle cannot be shared between
// threads. A `static OnceLock<Surface>` can never compile. Wasm is
// single-threaded, so the correct home is thread_local, which needs
// neither Send nor Sync. The surface stays alive here for as long as
// rendering uses it; dropping it in init was a fake init.
thread_local! {
    static STATE: RefCell<Option<(wgpu::Surface<'static>, Arc<GpuContext>)>> = RefCell::new(None);
}

fn stored_ctx() -> Option<Arc<GpuContext>> {
    STATE.with(|s| s.borrow().as_ref().map(|(_, ctx)| ctx.clone()))
}

fn is_init() -> bool {
    STATE.with(|s| s.borrow().is_some())
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn init(canvas_id: &str) -> Result<(), JsValue> {
    if is_init() {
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
    // Same Instance for surface and adapter. GpuContext::new would create a
    // second, different Instance internally, and a Surface from one Instance
    // must not be passed to an adapter from another.
    let ctx = Arc::new(GpuContext::from_instance(&instance, Some(&surface)).await);
    STATE.with(|s| *s.borrow_mut() = Some((surface, ctx)));
    let _ = JsFuture::from(wasm_bindgen_futures::js_sys::Promise::resolve(&JsValue::UNDEFINED)).await;
    Ok(())
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub async fn gpu_sum(data: Vec<f32>) -> f32 {
    // Clone the Arc out of thread_local before any await, never hold the
    // RefCell borrow across an await.
    let ctx = match stored_ctx() {
        Some(ctx) => ctx,
        None => Arc::new(GpuContext::new(None).await),
    };
    let kernels = patina_compute::Kernels::new(&ctx);
    let col = patina_compute::Column::from_vec(&ctx, &data);
    col.sum(&ctx, &kernels).await
}
