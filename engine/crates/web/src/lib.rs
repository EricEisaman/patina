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

#[cfg(target_arch = "wasm32")]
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

/// One real k-means assignment step on the GPU. Event-driven only:
/// each GPU dispatch is followed by an await on the map event, no poll
/// loop, no timeout, no sleep. Returns assignments, one u32 per point.
/// Validates lengths and returns Err instead of panicking on bad input.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub async fn kmeans_step(points: Vec<f32>, centroids: Vec<f32>, n: u32, d: u32, k: u32) -> Result<Vec<u32>, JsValue> {
    if d == 0 || k == 0 {
        return Err(JsValue::from_str("kmeans_step: d and k must be > 0"));
    }
    if points.len() != (n as usize) * (d as usize) {
        return Err(JsValue::from_str("kmeans_step: points.len() must equal n * d"));
    }
    if centroids.len() != (k as usize) * (d as usize) {
        return Err(JsValue::from_str("kmeans_step: centroids.len() must equal k * d"));
    }
    // Clone the Arc out of thread_local before any await, never hold the
    // RefCell borrow across an await.
    let ctx = match stored_ctx() {
        Some(ctx) => ctx,
        None => Arc::new(GpuContext::new(None).await),
    };
    let kernels = patina_compute::Kernels::new(&ctx);
    let points_buf = patina_core::GpuBuf::<f32>::from_slice(&ctx, &points, wgpu::BufferUsages::STORAGE);
    let centroids_buf = patina_core::GpuBuf::<f32>::from_slice(&ctx, &centroids, wgpu::BufferUsages::STORAGE);
    let out = kernels.kmeans_assign(&ctx, &points_buf, n, d, &centroids_buf, k);
    Ok(out.read(&ctx).await)
}

/// Web wrapper around `KernelMlp`, the trainable WebGPU MLP.
/// Semantic distinction: this is the Kernel side, not Burn.
/// - `KernelMlpModel` (this): trains (`train`) and runs a differentiable
///   `forward` on the single patina `GpuContext`. Web only.
/// - `BurnMlp` (`patina-dl`, native only): inference-only, exposes only
///   `infer` / `predict`, never `train` or `forward`.
/// JS: `const model = KernelMlpModel.create(784, 128, 10, 0.1);`
/// `await model.train(xs, ys, epochs)` trains in place and returns losses.
/// `await model.forward(x)` returns logits. Weights stay in the model;
/// `w1()`, `b1()`, `w2()`, `b2()` expose them as separate arrays when
/// JS needs to persist them. No flat `[losses, w1, b1, w2, b2]` layout.
/// Single GpuContext: Burn is not used on web because Burn owns its own
/// wgpu/CubeCL runtime, which would be a second WebGPU Instance/Device.
/// Event-driven only: GPU dispatch then await map event, no polling, no timeout.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct KernelMlpModel {
    inner: patina_compute::KernelMlp,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl KernelMlpModel {
    /// Fallible factory. `wasm-bindgen` constructors cannot return `Result`,
    /// so construction is a static `create`, not `new`.
    /// JS: `const model = KernelMlpModel.create(784, 128, 10, 0.1);`
    /// Throws a JS error on invalid dims / lr, never panics.
    pub fn create(input_dim: usize, hidden_dim: usize, output_dim: usize, learning_rate: f32) -> Result<KernelMlpModel, JsValue> {
        let config = patina_compute::KernelMlpConfig::new(input_dim, hidden_dim, output_dim, learning_rate, 0x9E37_79B9_7F4A_7C15)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(Self { inner: patina_compute::KernelMlp::new(config) })
    }

    pub fn input_dim(&self) -> usize { self.inner.config().input_dim }
    pub fn hidden_dim(&self) -> usize { self.inner.config().hidden_dim }
    pub fn output_dim(&self) -> usize { self.inner.config().output_dim }
    pub fn learning_rate(&self) -> f32 { self.inner.config().learning_rate }

    pub fn set_learning_rate(&mut self, lr: f32) -> Result<(), JsValue> {
        self.inner.set_learning_rate(lr).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Train on a caller-supplied dataset. xs is n * input_dim, ys is n.
    /// Dataset is validated by patina-compute Dataset::new. Returns losses.
    pub async fn train(&mut self, xs: Vec<f32>, ys: Vec<u32>, epochs: u32) -> Result<Vec<f32>, JsValue> {
        if epochs == 0 || epochs > 200 {
            return Err(JsValue::from_str("KernelMlpModel.train: epochs must be 1..=200"));
        }
        let dataset = patina_compute::Dataset::new(xs, ys, self.inner.config().input_dim, self.inner.config().output_dim)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let ctx = match stored_ctx() {
            Some(ctx) => ctx,
            None => Arc::new(GpuContext::new(None).await),
        };
        let kernels = patina_compute::Kernels::new(&ctx);
        let history = self.inner.train(&ctx, &kernels, &dataset, epochs as usize).await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(history.losses)
    }

    /// Train on the synthetic block dataset. Documented as synthetic, not MNIST.
    pub async fn train_synthetic(&mut self, epochs: u32) -> Result<Vec<f32>, JsValue> {
        if epochs == 0 || epochs > 200 {
            return Err(JsValue::from_str("KernelMlpModel.train_synthetic: epochs must be 1..=200"));
        }
        let dataset = patina_compute::Dataset::synthetic_block(self.inner.config().input_dim, self.inner.config().output_dim, 2)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let ctx = match stored_ctx() {
            Some(ctx) => ctx,
            None => Arc::new(GpuContext::new(None).await),
        };
        let kernels = patina_compute::Kernels::new(&ctx);
        let history = self.inner.train(&ctx, &kernels, &dataset, epochs as usize).await
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        Ok(history.losses)
    }

    pub async fn forward(&self, input: Vec<f32>) -> Result<Vec<f32>, JsValue> {
        let ctx = match stored_ctx() {
            Some(ctx) => ctx,
            None => Arc::new(GpuContext::new(None).await),
        };
        let kernels = patina_compute::Kernels::new(&ctx);
        self.inner.forward(&ctx, &kernels, &input).await
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub async fn predict(&self, input: Vec<f32>) -> Result<u32, JsValue> {
        let ctx = match stored_ctx() {
            Some(ctx) => ctx,
            None => Arc::new(GpuContext::new(None).await),
        };
        let kernels = patina_compute::Kernels::new(&ctx);
        self.inner.predict(&ctx, &kernels, &input).await
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub async fn accuracy(&self, xs: Vec<f32>, ys: Vec<u32>) -> Result<f32, JsValue> {
        let dataset = patina_compute::Dataset::new(xs, ys, self.inner.config().input_dim, self.inner.config().output_dim)
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let ctx = match stored_ctx() {
            Some(ctx) => ctx,
            None => Arc::new(GpuContext::new(None).await),
        };
        let kernels = patina_compute::Kernels::new(&ctx);
        self.inner.accuracy(&ctx, &kernels, &dataset).await
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn w1(&self) -> Vec<f32> { self.inner.weights().w1.clone() }
    pub fn b1(&self) -> Vec<f32> { self.inner.weights().b1.clone() }
    pub fn w2(&self) -> Vec<f32> { self.inner.weights().w2.clone() }
    pub fn b2(&self) -> Vec<f32> { self.inner.weights().b2.clone() }

    pub fn set_weights(&mut self, w1: Vec<f32>, b1: Vec<f32>, w2: Vec<f32>, b2: Vec<f32>) -> Result<(), JsValue> {
        let weights = patina_compute::KernelMlpWeights { w1, b1, w2, b2 };
        self.inner.set_weights(weights).map_err(|e| JsValue::from_str(&e.to_string()))
    }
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
