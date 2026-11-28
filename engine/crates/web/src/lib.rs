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

/// Real MLP forward pass on the web, on the single patina GpuContext.
/// 784 -> 128 (ReLU) -> 10 (logits), using patina-compute dense kernels.
/// This is the Burn alternative for web: Burn owns its own wgpu/CubeCL
/// runtime, which would be a second WebGPU Instance/Device competing with
/// patina's single GpuContext. Highest WebGPU integrity means one
/// Instance, one Device, one Queue for all web GPU work, so web uses the
/// kernel MLP, not Burn. Burn stays native (see patina-dl).
/// Weights/biases come from JS, so trained weights can be passed in.
/// Demo weights in the example page are deterministic pseudo-weights,
/// not trained MNIST weights. Event-driven only: GPU dispatch then await
/// on the map event, no poll loop, no timeout, no sleep.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub async fn mlp_forward(
    input_784: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
) -> Result<Vec<f32>, JsValue> {
    if input_784.len() != 784 {
        return Err(JsValue::from_str("mlp_forward: input must be 784 f32"));
    }
    if w1.len() != 784 * 128 || b1.len() != 128 {
        return Err(JsValue::from_str("mlp_forward: w1 must be 784*128, b1 must be 128"));
    }
    if w2.len() != 128 * 10 || b2.len() != 10 {
        return Err(JsValue::from_str("mlp_forward: w2 must be 128*10, b2 must be 10"));
    }
    let ctx = match stored_ctx() {
        Some(ctx) => ctx,
        None => Arc::new(GpuContext::new(None).await),
    };
    let kernels = patina_compute::Kernels::new(&ctx);
    let x = patina_core::GpuBuf::<f32>::from_slice(&ctx, &input_784, wgpu::BufferUsages::STORAGE);
    let w1_buf = patina_core::GpuBuf::<f32>::from_slice(&ctx, &w1, wgpu::BufferUsages::STORAGE);
    let b1_buf = patina_core::GpuBuf::<f32>::from_slice(&ctx, &b1, wgpu::BufferUsages::STORAGE);
    let w2_buf = patina_core::GpuBuf::<f32>::from_slice(&ctx, &w2, wgpu::BufferUsages::STORAGE);
    let b2_buf = patina_core::GpuBuf::<f32>::from_slice(&ctx, &b2, wgpu::BufferUsages::STORAGE);
    let hidden = kernels.dense(&ctx, &x, 1, 784, &w1_buf, 128, &b1_buf, true);
    let logits = kernels.dense(&ctx, &hidden, 1, 128, &w2_buf, 10, &b2_buf, false);
    Ok(logits.read(&ctx).await)
}

/// Real training for the web MLP. Returns a flat array:
/// [losses (epochs), w1 (784*128), b1 (128), w2 (128*10), b2 (10)].
/// JS slices it by those lengths. Training is SGD with cross-entropy,
/// forward on WebGPU, backward + update on CPU (see train_mlp).
/// Dataset is synthetic and documented as such, not MNIST: 20 samples,
/// 2 per class, each class has a distinct block of 20 ones in the
/// 784-vector plus small deterministic noise. Init weights are
/// deterministic small values, not trained. After training, pass the
/// returned w1/b1/w2/b2 to mlp_forward for inference. Event-driven
/// only: each forward awaits the GPU map event.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub async fn mlp_train(epochs: u32, lr: f32) -> Result<Vec<f32>, JsValue> {
    if epochs == 0 || epochs > 200 {
        return Err(JsValue::from_str("mlp_train: epochs must be 1..=200"));
    }
    if !(lr > 0.0 && lr < 1.0) {
        return Err(JsValue::from_str("mlp_train: lr must be in (0, 1)"));
    }
    let ctx = match stored_ctx() {
        Some(ctx) => ctx,
        None => Arc::new(GpuContext::new(None).await),
    };
    let kernels = patina_compute::Kernels::new(&ctx);
    // Deterministic init, documented as init, not trained.
    let mut w1 = vec![0.0f32; 784 * 128];
    for i in 0..784 {
        for j in 0..128 {
            w1[i * 128 + j] = (((i * 31 + j * 17) % 100) as f32 / 100.0 - 0.5) * 0.1;
        }
    }
    let b1 = vec![0.0f32; 128];
    let mut w2 = vec![0.0f32; 128 * 10];
    for i in 0..128 {
        for j in 0..10 {
            w2[i * 10 + j] = (((i * 13 + j * 29) % 100) as f32 / 100.0 - 0.5) * 0.1;
        }
    }
    let b2 = vec![0.0f32; 10];
    // Synthetic dataset, not MNIST. 20 samples, 2 per class.
    let n_samples = 20usize;
    let mut xs = vec![0.0f32; n_samples * 784];
    let mut ys = vec![0u32; n_samples];
    for s in 0..n_samples {
        let c = (s / 2) as usize;
        ys[s] = c as u32;
        for k in 0..20 {
            xs[s * 784 + c * 70 + k] = 1.0;
        }
        for i in 0..784 {
            xs[s * 784 + i] += (((s * 37 + i * 11) % 100) as f32 / 100.0) * 0.1;
        }
    }
    let trained = patina_compute::train_mlp(&ctx, &kernels, &w1, &b1, &w2, &b2, &xs, &ys, n_samples, epochs as usize, lr).await;
    let mut out = Vec::with_capacity(epochs as usize + 784 * 128 + 128 + 128 * 10 + 10);
    out.extend_from_slice(&trained.losses);
    out.extend_from_slice(&trained.w1);
    out.extend_from_slice(&trained.b1);
    out.extend_from_slice(&trained.w2);
    out.extend_from_slice(&trained.b2);
    Ok(out)
}

/// Train on a caller-supplied dataset, not synthetic.
/// xs is n_samples * 784 row-major f32, ys is n_samples labels 0..9.
/// Same output layout as mlp_train: [losses (epochs), w1, b1, w2, b2].
/// Validates lengths and labels, returns Err instead of training on bad data.
/// Dataset comes from JS: file upload (FileReader) or remote URL (fetch).
/// Rust does not fetch URLs itself; the browser does, so CORS applies.
/// Event-driven only: GPU dispatch then await map event per sample.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub async fn mlp_train_dataset(
    xs: Vec<f32>,
    ys: Vec<u32>,
    n_samples: u32,
    epochs: u32,
    lr: f32,
) -> Result<Vec<f32>, JsValue> {
    if n_samples == 0 || n_samples > 1000 {
        return Err(JsValue::from_str("mlp_train_dataset: n_samples must be 1..=1000"));
    }
    if epochs == 0 || epochs > 200 {
        return Err(JsValue::from_str("mlp_train_dataset: epochs must be 1..=200"));
    }
    if !(lr > 0.0 && lr < 1.0) {
        return Err(JsValue::from_str("mlp_train_dataset: lr must be in (0, 1)"));
    }
    if xs.len() != (n_samples as usize) * 784 {
        return Err(JsValue::from_str("mlp_train_dataset: xs.len() must equal n_samples * 784"));
    }
    if ys.len() != n_samples as usize {
        return Err(JsValue::from_str("mlp_train_dataset: ys.len() must equal n_samples"));
    }
    for (i, v) in xs.iter().enumerate() {
        if !v.is_finite() {
            return Err(JsValue::from_str(&format!("mlp_train_dataset: xs[{i}] is not finite")));
        }
    }
    for (i, y) in ys.iter().enumerate() {
        if *y > 9 {
            return Err(JsValue::from_str(&format!("mlp_train_dataset: ys[{i}] must be 0..9")));
        }
    }
    let ctx = match stored_ctx() {
        Some(ctx) => ctx,
        None => Arc::new(GpuContext::new(None).await),
    };
    let kernels = patina_compute::Kernels::new(&ctx);
    let mut w1 = vec![0.0f32; 784 * 128];
    for i in 0..784 {
        for j in 0..128 {
            w1[i * 128 + j] = (((i * 31 + j * 17) % 100) as f32 / 100.0 - 0.5) * 0.1;
        }
    }
    let b1 = vec![0.0f32; 128];
    let mut w2 = vec![0.0f32; 128 * 10];
    for i in 0..128 {
        for j in 0..10 {
            w2[i * 10 + j] = (((i * 13 + j * 29) % 100) as f32 / 100.0 - 0.5) * 0.1;
        }
    }
    let b2 = vec![0.0f32; 10];
    let trained = patina_compute::train_mlp(&ctx, &kernels, &w1, &b1, &w2, &b2, &xs, &ys, n_samples as usize, epochs as usize, lr).await;
    let mut out = Vec::with_capacity(epochs as usize + 784 * 128 + 128 + 128 * 10 + 10);
    out.extend_from_slice(&trained.losses);
    out.extend_from_slice(&trained.w1);
    out.extend_from_slice(&trained.b1);
    out.extend_from_slice(&trained.w2);
    out.extend_from_slice(&trained.b2);
    Ok(out)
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
