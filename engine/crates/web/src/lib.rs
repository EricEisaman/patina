use patina_compute::{DataFrame, Dataset, KernelMlp, KernelMlpConfig, KernelMlpWeights, Kernels, TrainingHistory};
use patina_core::{GpuBuf, GpuContext};
use patina_gfx3d::{Camera, Instance, Mesh, Renderer};
use std::cell::RefCell;
use std::sync::Arc;
use wasm_bindgen::prelude::*;
use glam::{Mat4, Vec3};

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

struct WebState {
    ctx: Option<Arc<GpuContext>>,
    compute_ctx: Option<Arc<GpuContext>>,
    surface: Option<&'static wgpu::Surface<'static>>,
    renderer: Option<Renderer>,
    meshes: Option<(Mesh, Mesh, Mesh)>,
    width: u32,
    height: u32,
    kernels: Option<(usize, Kernels)>,
}

impl WebState {
    const fn new() -> Self {
        Self { ctx: None, compute_ctx: None, surface: None, renderer: None, meshes: None, width: 0, height: 0, kernels: None }
    }
}

thread_local! {
    static STATE: RefCell<WebState> = RefCell::new(WebState::new());
}

fn require_ctx() -> Result<Arc<GpuContext>, JsValue> {
    STATE.with(|s| {
        let s = s.borrow();
        if let Some(ctx) = &s.ctx {
            return Ok(ctx.clone());
        }
        if let Some(ctx) = &s.compute_ctx {
            return Ok(ctx.clone());
        }
        Err(JsValue::from_str("GPU not initialized: call init(canvas_id) or init_compute() first"))
    })
}

fn cached_kernels(ctx: &Arc<GpuContext>) -> Kernels {
    let key = Arc::as_ptr(ctx) as usize;
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if let Some((k, kernels)) = &s.kernels {
            if *k == key {
                return kernels.clone();
            }
        }
        let kernels = Kernels::new(ctx);
        s.kernels = Some((key, kernels.clone()));
        kernels
    })
}

fn err(e: impl ToString) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// Surface init. WebGPU only, wasm32 only, event driven. No WebGL fallback, no CPU fallback.
/// JS just calls this, then calls render_scene per frame. One GpuContext for this canvas.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn init(canvas_id: &str) -> Result<(), JsValue> {
    let window = web_sys::window().ok_or("no window")?;
    let document = window.document().ok_or("no document")?;
    let canvas = document
        .get_element_by_id(canvas_id)
        .ok_or("canvas not found")?
        .dyn_into::<web_sys::HtmlCanvasElement>()?;
    let width = canvas.width();
    let height = canvas.height();
    if width == 0 || height == 0 {
        return Err(JsValue::from_str("canvas has zero size"));
    }
    // Leak the Instance so the Surface can be 'static. GpuContext::from_instance
    // takes &Instance, the Surface must outlive the call, and render_scene
    // needs the Surface on later frames. This is the wgpu 'static surface pattern.
    // Canvas exists only on wasm32 in wgpu 26, so this whole fn is cfg-gated to wasm32.
    let instance: &'static wgpu::Instance = Box::leak(Box::new(wgpu::Instance::new(&wgpu::InstanceDescriptor::default())));
    let surface = instance
        .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
        .map_err(err)?;
    let surface: &'static wgpu::Surface<'static> = Box::leak(Box::new(surface));
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(surface),
            force_fallback_adapter: false,
        })
        .await
        .map_err(err)?;
    let caps = surface.get_capabilities(&adapter);
    let format = caps.formats.first().copied().ok_or("no surface format")?;
    let ctx = Arc::new(GpuContext::from_instance(instance, Some(surface)).await);
    let config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width,
        height,
        present_mode: wgpu::PresentMode::Fifo,
        alpha_mode: wgpu::CompositeAlphaMode::Auto,
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
    };
    surface.configure(&ctx.device, &config);
    let renderer = Renderer::new(ctx.clone(), format, width, height);
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.ctx = Some(ctx);
        s.surface = Some(surface);
        s.renderer = Some(renderer);
        s.width = width;
        s.height = height;
    });
    Ok(())
}

/// Host build of init. patina-web is wasm32 WebGPU only. On host, cargo check
/// must still compile, so this returns a real error instead of a fake surface.
/// No fallback, no WebGL, no CPU render.
#[cfg(not(target_arch = "wasm32"))]
#[wasm_bindgen]
pub async fn init(_canvas_id: &str) -> Result<(), JsValue> {
    Err(JsValue::from_str("init(canvas_id) requires wasm32 WebGPU"))
}

/// Compute init. One GpuContext for compute-only pages. Explicit, idempotent.
/// JS just calls this once, then calls gpu_sum, kmeans_step, or KernelMlpModel.
#[wasm_bindgen]
pub async fn init_compute() -> Result<(), JsValue> {
    let already = STATE.with(|s| s.borrow().compute_ctx.is_some());
    if already {
        return Ok(());
    }
    let ctx = Arc::new(GpuContext::new(None).await);
    STATE.with(|s| s.borrow_mut().compute_ctx = Some(ctx));
    Ok(())
}

/// Real render. JS passes UI values, Rust builds instances, camera, and draws.
/// No placeholder, no fake frame.
#[wasm_bindgen]
pub fn render_scene(
    mesh_kind: u32,
    azimuth: f32,
    elevation: f32,
    distance: f32,
    t: f32,
    r: f32,
    g: f32,
    b: f32,
    count: u32,
    layout: u32,
    cr: f32,
    cg: f32,
    cb: f32,
) -> Result<(), JsValue> {
    if count == 0 || count > 64 {
        return Err(JsValue::from_str("count must be 1..=64"));
    }
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        // Disjoint field borrows. Holding renderer mutably must not block
        // reading width / height / meshes: they are different fields of
        // the same WebState. Destructuring splits the borrow so the
        // borrow checker sees the fields as disjoint. No clone of Mesh,
        // no copy of Renderer, no second GpuContext.
        let WebState { ctx, surface, renderer, meshes, width, height, .. } = &mut *s;
        let ctx = ctx.clone().ok_or("call init(canvas_id) first")?;
        let surface = (*surface).ok_or("call init(canvas_id) first")?;
        let renderer = renderer.as_mut().ok_or("call init(canvas_id) first")?;
        let width = *width;
        let height = *height;
        if meshes.is_none() {
            let tri = Mesh::triangle(&ctx);
            let quad = Mesh::quad(&ctx);
            let cube = Mesh::cube(&ctx);
            *meshes = Some((tri, quad, cube));
        }
        let (tri, quad, cube) = meshes.as_ref().ok_or("meshes missing")?;
        let mesh = match mesh_kind {
            0 => tri,
            1 => quad,
            2 => cube,
            _ => return Err(JsValue::from_str("mesh must be 0 triangle, 1 quad, 2 cube")),
        };
        let color = [r, g, b, 1.0];
        let mut instances = Vec::with_capacity(count as usize);
        match layout {
            0 => {
                let model = Mat4::from_rotation_y(t);
                instances.push(Instance::with_model(model.to_cols_array_2d(), color));
            }
            1 => {
                let side = (count as f32).sqrt().ceil() as u32;
                let spacing = 1.8f32;
                let off = (side - 1) as f32 * spacing * 0.5;
                for i in 0..count {
                    let row = i / side;
                    let col = i % side;
                    let x = col as f32 * spacing - off;
                    let z = row as f32 * spacing - off;
                    let model = Mat4::from_translation(Vec3::new(x, 0.0, z)) * Mat4::from_rotation_y(t + i as f32 * 0.4);
                    instances.push(Instance::with_model(model.to_cols_array_2d(), color));
                }
            }
            2 => {
                let radius = 2.2f32;
                for i in 0..count {
                    let a = i as f32 * std::f32::consts::TAU / count as f32;
                    let x = a.cos() * radius;
                    let z = a.sin() * radius;
                    let model = Mat4::from_translation(Vec3::new(x, 0.0, z)) * Mat4::from_rotation_y(t + a);
                    instances.push(Instance::with_model(model.to_cols_array_2d(), color));
                }
            }
            _ => return Err(JsValue::from_str("layout must be 0 single, 1 grid, 2 ring")),
        }
        let inst_buf = GpuBuf::<Instance>::from_slice(&ctx, &instances, wgpu::BufferUsages::VERTEX);
        let aspect = width as f32 / height as f32;
        let cam = Camera::orbit(Vec3::ZERO, azimuth, elevation, distance, aspect);
        renderer.set_camera_from(&cam);
        renderer.set_clear_color(wgpu::Color { r: cr as f64, g: cg as f64, b: cb as f64, a: 1.0 });
        let frame = surface.get_current_texture().map_err(|e| err(e))?;
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        renderer.render(&view, &[ (mesh, &inst_buf.raw, count) ]);
        frame.present();
        Ok(())
    })
}

/// Real GPU sum. JS passes a Float32Array, Rust runs the reduce kernel.
#[wasm_bindgen]
pub async fn gpu_sum(data: Vec<f32>) -> Result<f32, JsValue> {
    let ctx = require_ctx()?;
    let kernels = cached_kernels(&ctx);
    let col = patina_compute::Column::from_vec(&ctx, &data);
    Ok(col.sum(&ctx, &kernels).await)
}

/// Top-tier DataFrame entry point. JS passes CSV text, Rust parses it into
/// a `DataFrame`, runs `describe` on the GPU (sum via reduce kernel),
/// and returns JSON. No JS CSV parsing, no JS stats.
#[wasm_bindgen]
pub async fn dataframe_describe(csv: String) -> Result<String, JsValue> {
    let df = DataFrame::from_csv(&csv).map_err(err)?;
    let ctx = require_ctx()?;
    let kernels = cached_kernels(&ctx);
    let stats = df.describe(&ctx, &kernels).await.map_err(err)?;
    let mut parts = Vec::new();
    for s in &stats {
        parts.push(format!(
            "{{\"name\":\"{}\",\"count\":{},\"sum\":{},\"mean\":{},\"min\":{},\"max\":{} }}",
            s.name, s.count, s.sum, s.mean, s.min, s.max
        ));
    }
    let skipped: Vec<String> = df.skipped_non_numeric.iter().map(|n| format!("\"{}\"", n)).collect();
    Ok(format!(
        "{{\"rows\":{},\"cols\":[{}],\"skipped_non_numeric\":[{}],\"stats\":[{}]}}",
        df.n_rows,
        df.column_names().iter().map(|n| format!("\"{}\"", n)).collect::<Vec<_>>().join(","),
        skipped.join(","),
        parts.join(",")
    ))
}

/// Full analysis in one call: correlation matrix, y ~ x regression on the
/// first two numeric columns, and group means by `label` if present.
/// K-means alone is low-brow. A data science page needs corr, regression,
/// groupby, and describe, not just one clustering demo.
#[wasm_bindgen]
pub async fn dataframe_analyze(csv: String) -> Result<String, JsValue> {
    let df = DataFrame::from_csv(&csv).map_err(err)?;
    let ctx = require_ctx()?;
    let kernels = cached_kernels(&ctx);
    let _ = (&ctx, &kernels);
    let corr = df.correlation();
    let names = df.column_names();
    let mut corr_parts = Vec::new();
    for c in &corr {
        corr_parts.push(format!("{{\"x\":\"{}\",\"y\":\"{}\",\"r\":{}}}", c.x, c.y, c.r));
    }
    let reg_json = if names.len() >= 2 {
        match df.linear_regression(names[0], names[1]) {
            Ok(r) => format!("{{\"x\":\"{}\",\"y\":\"{}\",\"slope\":{},\"intercept\":{},\"r2\":{}}}", r.x, r.y, r.slope, r.intercept, r.r2),
            Err(e) => format!("{{\"error\":\"{}\"}}", e),
        }
    } else { "{\"error\":\"need 2 numeric columns\"}".to_string() };
    let group_json = if names.iter().any(|n| *n == "label") && names.len() >= 1 {
        let value = names.iter().find(|n| **n != "label").copied().unwrap_or(names[0]);
        match df.group_mean("label", value) {
            Ok(gs) => {
                let parts: Vec<String> = gs.iter().map(|g| format!("{{\"group\":{},\"mean\":{},\"count\":{}}}", g.group, g.mean, g.count)).collect();
                format!("{{\"by\":\"label\",\"value\":\"{}\",\"rows\":[{}]}}", value, parts.join(","))
            }
            Err(e) => format!("{{\"error\":\"{}\"}}", e),
        }
    } else { "{\"error\":\"no label column\"}".to_string() };
    Ok(format!(
        "{{\"rows\":{},\"cols\":[{}],\"corr\":[{}],\"regression\":{},\"group_mean\":{}}}",
        df.n_rows,
        names.iter().map(|n| format!("\"{}\"", n)).collect::<Vec<_>>().join(","),
        corr_parts.join(","),
        reg_json,
        group_json
    ))
}

/// Real k-means step. JS passes points, centroids. Rust runs kmeans_assign and reads back assignments.
/// points is n*d, centroids is k*d, returns n assignments.
#[wasm_bindgen]
pub async fn kmeans_step(points: Vec<f32>, n: u32, d: u32, centroids: Vec<f32>, k: u32) -> Result<Vec<u32>, JsValue> {
    if n == 0 || d == 0 || k == 0 {
        return Err(JsValue::from_str("n, d, k must be > 0"));
    }
    if points.len() != (n * d) as usize {
        return Err(JsValue::from_str("points.len must equal n*d"));
    }
    if centroids.len() != (k * d) as usize {
        return Err(JsValue::from_str("centroids.len must equal k*d"));
    }
    let ctx = require_ctx()?;
    let kernels = cached_kernels(&ctx);
    let points_buf = GpuBuf::<f32>::from_slice(&ctx, &points, wgpu::BufferUsages::STORAGE);
    let centroids_buf = GpuBuf::<f32>::from_slice(&ctx, &centroids, wgpu::BufferUsages::STORAGE);
    let out = kernels.kmeans_assign(&ctx, &points_buf, n, d, &centroids_buf, k);
    Ok(out.read(&ctx).await)
}

/// Trainable MLP. JS just calls create, train_one_epoch, train, forward, predict, accuracy.
/// Rust owns weights, config, kernels, and the single GpuContext. No JS training logic.
#[wasm_bindgen]
pub struct KernelMlpModel {
    inner: KernelMlp,
    kernels: Kernels,
    ctx: Arc<GpuContext>,
}

#[wasm_bindgen]
impl KernelMlpModel {
    #[wasm_bindgen]
    pub fn create(input_dim: u32, hidden_dim: u32, output_dim: u32, learning_rate: f32) -> Result<KernelMlpModel, JsValue> {
        let ctx = require_ctx()?;
        let kernels = cached_kernels(&ctx);
        let config = KernelMlpConfig::new(
            input_dim as usize,
            hidden_dim as usize,
            output_dim as usize,
            learning_rate,
            0x9E37_79B9_7F4A_7C15,
        )
        .map_err(err)?;
        Ok(Self { inner: KernelMlp::new(config), kernels, ctx })
    }

    #[wasm_bindgen]
    pub async fn train_one_epoch(&mut self, xs: Vec<f32>, ys: Vec<u32>) -> Result<f32, JsValue> {
        let ds = Dataset::new(xs, ys, self.inner.config().input_dim, self.inner.config().output_dim).map_err(err)?;
        self.inner.train_one_epoch(&self.ctx, &self.kernels, &ds).await.map_err(err)
    }

    #[wasm_bindgen]
    pub async fn train(&mut self, xs: Vec<f32>, ys: Vec<u32>, epochs: usize) -> Result<Vec<f32>, JsValue> {
        let ds = Dataset::new(xs, ys, self.inner.config().input_dim, self.inner.config().output_dim).map_err(err)?;
        let hist: TrainingHistory = self.inner.train(&self.ctx, &self.kernels, &ds, epochs).await.map_err(err)?;
        Ok(hist.losses)
    }

    #[wasm_bindgen]
    pub async fn train_synthetic(&mut self, samples_per_class: usize, epochs: usize) -> Result<Vec<f32>, JsValue> {
        let cfg = self.inner.config();
        let ds = Dataset::synthetic_block(cfg.input_dim, cfg.output_dim, samples_per_class).map_err(err)?;
        let hist = self.inner.train(&self.ctx, &self.kernels, &ds, epochs).await.map_err(err)?;
        Ok(hist.losses)
    }

    #[wasm_bindgen]
    pub async fn forward(&self, input: Vec<f32>) -> Result<Vec<f32>, JsValue> {
        self.inner.forward(&self.ctx, &self.kernels, &input).await.map_err(err)
    }

    #[wasm_bindgen]
    pub async fn predict(&self, input: Vec<f32>) -> Result<u32, JsValue> {
        self.inner.predict(&self.ctx, &self.kernels, &input).await.map_err(err)
    }

    #[wasm_bindgen]
    pub async fn accuracy(&self, xs: Vec<f32>, ys: Vec<u32>) -> Result<f32, JsValue> {
        let ds = Dataset::new(xs, ys, self.inner.config().input_dim, self.inner.config().output_dim).map_err(err)?;
        self.inner.accuracy(&self.ctx, &self.kernels, &ds).await.map_err(err)
    }

    #[wasm_bindgen]
    pub fn input_dim(&self) -> u32 {
        self.inner.config().input_dim as u32
    }

    #[wasm_bindgen]
    pub fn hidden_dim(&self) -> u32 {
        self.inner.config().hidden_dim as u32
    }

    #[wasm_bindgen]
    pub fn output_dim(&self) -> u32 {
        self.inner.config().output_dim as u32
    }

    #[wasm_bindgen]
    pub fn learning_rate(&self) -> f32 {
        self.inner.config().learning_rate
    }

    #[wasm_bindgen]
    pub fn set_learning_rate(&mut self, lr: f32) -> Result<(), JsValue> {
        self.inner.set_learning_rate(lr).map_err(err)
    }

    #[wasm_bindgen]
    pub fn w1(&self) -> Vec<f32> {
        self.inner.weights().w1.clone()
    }

    #[wasm_bindgen]
    pub fn b1(&self) -> Vec<f32> {
        self.inner.weights().b1.clone()
    }

    #[wasm_bindgen]
    pub fn w2(&self) -> Vec<f32> {
        self.inner.weights().w2.clone()
    }

    #[wasm_bindgen]
    pub fn b2(&self) -> Vec<f32> {
        self.inner.weights().b2.clone()
    }

    #[wasm_bindgen]
    pub fn set_weights(&mut self, w1: Vec<f32>, b1: Vec<f32>, w2: Vec<f32>, b2: Vec<f32>) -> Result<(), JsValue> {
        let w = KernelMlpWeights { w1, b1, w2, b2 };
        self.inner.set_weights(w).map_err(err)
    }
}
