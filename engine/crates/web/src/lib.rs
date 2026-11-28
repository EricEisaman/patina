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
/// Full scene: one renderer, three meshes (triangle / quad / cube),
/// one instance buffer sized for 64 instances. Created once, reused.
struct Scene {
    renderer: patina_gfx3d::Renderer,
    meshes: Vec<patina_gfx3d::Mesh>,
    instance_buf: patina_core::GpuBuf<patina_gfx3d::Instance>,
}

thread_local! {
    static STATE: RefCell<Option<(wgpu::Surface<'static>, Arc<GpuContext>, wgpu::TextureFormat, u32, u32)>> = RefCell::new(None);
    static SCENE: RefCell<Option<Scene>> = RefCell::new(None);
}

fn stored_ctx() -> Option<Arc<GpuContext>> {
    STATE.with(|s| s.borrow().as_ref().map(|(_, ctx, _, _, _)| ctx.clone()))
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
    // Configure the surface now, or get_current_texture panics on first draw.
    // Second adapter request from the same Instance is the same adapter.
    let adapter = instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: Some(&surface),
        force_fallback_adapter: false,
    }).await.map_err(|e| format!("no adapter for surface: {e:?}"))?;
    let caps = surface.get_capabilities(&adapter);
    let format = caps.formats.first().copied().ok_or("no surface format")?;
    let width = canvas.width().max(1);
    let height = canvas.height().max(1);
    surface.configure(&ctx.device, &wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width,
        height,
        present_mode: wgpu::PresentMode::Fifo,
        alpha_mode: wgpu::CompositeAlphaMode::Auto,
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
    });
    STATE.with(|s| *s.borrow_mut() = Some((surface, ctx, format, width, height)));
    let _ = JsFuture::from(wasm_bindgen_futures::js_sys::Promise::resolve(&JsValue::UNDEFINED)).await;
    Ok(())
}

/// Full-featured 3D draw: mesh / camera / color / instances.
/// Call after `init(canvas_id)`. Event-driven: JS drives frames with
/// `requestAnimationFrame` and passes camera + spin.
/// - `mesh_kind`: 0 = triangle, 1 = quad, 2 = cube
/// - `azimuth`, `elevation`, `distance`: orbit camera via `Camera::orbit`
/// - `spin`: rotation around Y (plus 0.5x around X)
/// - `r,g,b`: instance color
/// - `instance_count`: 1..=64
/// - `layout`: 0 = single, 1 = grid, 2 = ring
/// - `clear_r,clear_g,clear_b`: clear color
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub fn render_scene(
    mesh_kind: u32,
    azimuth: f32,
    elevation: f32,
    distance: f32,
    spin: f32,
    r: f32,
    g: f32,
    b: f32,
    instance_count: u32,
    layout: u32,
    clear_r: f32,
    clear_g: f32,
    clear_b: f32,
) -> Result<(), JsValue> {
    if mesh_kind > 2 { return Err(JsValue::from_str("render_scene: mesh_kind must be 0, 1, or 2")); }
    if !(azimuth.is_finite() && elevation.is_finite() && distance.is_finite() && spin.is_finite()) {
        return Err(JsValue::from_str("render_scene: camera / spin must be finite"));
    }
    if !(distance > 0.0) { return Err(JsValue::from_str("render_scene: distance must be > 0")); }
    if instance_count == 0 || instance_count > 64 {
        return Err(JsValue::from_str("render_scene: instance_count must be 1..=64"));
    }
    if layout > 2 { return Err(JsValue::from_str("render_scene: layout must be 0, 1, or 2")); }
    STATE.with(|s| {
        let borrowed = s.borrow();
        let (surface, ctx, format, width, height) = match borrowed.as_ref() {
            Some(v) => v,
            None => return Err(JsValue::from_str("render_scene: call init(canvas_id) first")),
        };
        let ctx = ctx.clone();
        let format = *format;
        let width = *width;
        let height = *height;
        SCENE.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.is_none() {
                let meshes = vec![
                    patina_gfx3d::Mesh::triangle(&ctx),
                    patina_gfx3d::Mesh::quad(&ctx),
                    patina_gfx3d::Mesh::cube(&ctx),
                ];
                let instances = vec![patina_gfx3d::Instance::identity([1.0, 1.0, 1.0, 1.0]); 64];
                let instance_buf = patina_core::GpuBuf::<patina_gfx3d::Instance>::from_slice(&ctx, &instances, wgpu::BufferUsages::VERTEX);
                let renderer = patina_gfx3d::Renderer::new(ctx.clone(), format, width, height);
                *guard = Some(Scene { renderer, meshes, instance_buf });
            }
            let scene = guard.as_mut().unwrap();
            // Orbit camera, same math as Camera::orbit in gfx3d.
            let cam = patina_gfx3d::Camera::orbit(
                glam::Vec3::ZERO, azimuth, elevation, distance, width as f32 / height as f32,
            );
            scene.renderer.set_camera_from(&cam);
            scene.renderer.set_clear_color(wgpu::Color { r: clear_r as f64, g: clear_g as f64, b: clear_b as f64, a: 1.0 });
            // Instances: single / grid / ring, all rotating with spin.
            let count = instance_count as usize;
            let mut instances = Vec::with_capacity(count);
            let color = [r, g, b, 1.0];
            if layout == 0 {
                let model = glam::Mat4::from_rotation_y(spin) * glam::Mat4::from_rotation_x(spin * 0.5);
                instances.push(patina_gfx3d::Instance::with_model(model.to_cols_array_2d(), color));
            } else if layout == 1 {
                let cols = (count as f32).sqrt().ceil() as usize;
                let rows = count.div_ceil(cols);
                for i in 0..count {
                    let col = i % cols; let row = i / cols;
                    let x = (col as f32 - (cols - 1) as f32 / 2.0) * 1.7;
                    let y = (row as f32 - (rows - 1) as f32 / 2.0) * 1.7;
                    let model = glam::Mat4::from_translation(glam::Vec3::new(x, y, 0.0))
                        * glam::Mat4::from_rotation_y(spin + i as f32 * 0.3)
                        * glam::Mat4::from_scale(glam::Vec3::splat(0.55));
                    instances.push(patina_gfx3d::Instance::with_model(model.to_cols_array_2d(), color));
                }
            } else {
                for i in 0..count {
                    let a = i as f32 / count as f32 * std::f32::consts::TAU;
                    let x = a.cos() * 1.8; let y = a.sin() * 1.8;
                    let model = glam::Mat4::from_translation(glam::Vec3::new(x, y, 0.0))
                        * glam::Mat4::from_rotation_y(spin + i as f32 * 0.3)
                        * glam::Mat4::from_scale(glam::Vec3::splat(0.5));
                    instances.push(patina_gfx3d::Instance::with_model(model.to_cols_array_2d(), color));
                }
            }
            ctx.queue.write_buffer(&scene.instance_buf.raw, 0, bytemuck::cast_slice(&instances));
            let frame = surface.get_current_texture().map_err(|e| JsValue::from_str(&format!("render_scene: get_current_texture failed: {e:?}")))?;
            let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
            scene.renderer.render(&view, &[(&scene.meshes[mesh_kind as usize], &scene.instance_buf.raw, count as u32)]);
            frame.present();
            Ok(())
        })
    })
}

/// Backward-compatible wrapper: one lit, rotating triangle.
/// Same as `render_scene(0, 0, 0.2, 3, angle, 0.25, 0.65, 0.95, 1, 0, 0, 0, 0)`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub fn render_triangle(angle_rad: f32) -> Result<(), JsValue> {
    render_scene(0, 0.0, 0.2, 3.0, angle_rad, 0.25, 0.65, 0.95, 1, 0, 0.0, 0.0, 0.0)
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
