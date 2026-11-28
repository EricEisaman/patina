<p align="center">
  <a href="https://github.com/EricEisaman/patina/actions"><img src="https://img.shields.io/github/actions/workflow/status/EricEisaman/patina/ci.yml?branch=main&label=build&style=flat-square&logo=github&color=2A9D8F" alt="Build"></a>
  <a href="https://github.com/EricEisaman/patina/blob/main/LICENSE"><img src="https://img.shields.io/github/license/EricEisaman/patina?style=flat-square&color=B87333" alt="License"></a>
  <a href="https://www.rust-lang.org"><img src="https://img.shields.io/badge/rust-1.85%2B-dea584?style=flat-square&logo=rust&logoColor=white" alt="Rust"></a>
  <img src="https://img.shields.io/badge/platform-windows%20%7C%20macOS%20%7C%20linux-1A2E2E?style=flat-square" alt="Platform">
  <a href="https://github.com/EricEisaman/patina"><img src="https://img.shields.io/github/last-commit/EricEisaman/patina?style=flat-square&color=1A2E2E" alt="Last commit"></a>
  <a href="https://github.com/EricEisaman/patina/stargazers"><img src="https://img.shields.io/github/stars/EricEisaman/patina?style=flat-square&color=B87333" alt="Stars"></a>
</p>

<p align="center">
  <a href="https://crates.io/crates/patina-core"><img src="https://img.shields.io/crates/v/patina-core?style=flat-square&color=2A9D8F&label=patina-core" alt="patina-core"></a>
  <a href="https://crates.io/crates/patina-compute"><img src="https://img.shields.io/crates/v/patina-compute?style=flat-square&color=2A9D8F&label=patina-compute" alt="patina-compute"></a>
  <a href="https://crates.io/crates/patina-dl"><img src="https://img.shields.io/crates/v/patina-dl?style=flat-square&color=2A9D8F&label=patina-dl" alt="patina-dl"></a>
  <a href="https://crates.io/crates/patina-web"><img src="https://img.shields.io/crates/v/patina-web?style=flat-square&color=2A9D8F&label=patina-web" alt="patina-web"></a>
  <a href="https://docs.rs/patina-core"><img src="https://img.shields.io/docsrs/patina-core?style=flat-square&color=1A2E2E&label=docs" alt="Docs"></a>
</p>

# patina

![Patina hero](assets/hero.jpg)

One shared WebGPU core for data science, deep learning, and 3D. Rust on native and web. No second GPU runtime, no CPU copies between modules.

- **`patina-core`**: one `GpuContext`, one `GpuBuf` type. Every module shares buffers.
- **`patina-compute`**: GPU columns, kernels, k-means, and the trainable `KernelMlp`.
- **`patina-dl`**: inference-only `BurnMlp` (native) + shared-buffer `Tensor2`.
- **`patina-gfx3d`**: camera, meshes, instanced renderer.
- **`patina-web`**: wasm-bindgen glue only. The only crate that touches the browser.
- **`patina-native`**: winit app for debugging.

## Quick start

Native:

```sh
cargo run -p patina-native
```

Web:

```sh
./scripts/build.sh
./scripts/serve.sh
# open http://127.0.0.1:8000/examples/
```

Examples are full-featured, not toys: `examples/triangle/` (3D scene: mesh, instances, orbit camera, color, spin), `examples/kmeans/` (GPU clustering on your CSVs, k / init / convergence, inertia, export), `examples/mlp/` (trainable MLP on your CSVs, any feature count / class count, split, scaling, confusion matrix, weights export). All three load custom datasets: upload up to 20 CSV / JSON files at once, load from URL, or use the built-in demos. Dataset format: CSV `x1,x2,...,label` with optional header row and string labels, or JSON `[[x1,x2,label], ...]` / `[{...}]`.

## Rules

1. Only `web` depends on `wasm-bindgen` / `web-sys`.
2. Share `wgpu::Buffer` handles, not CPU copies. A `Column`, a `Tensor2`, and a vertex buffer can be the same allocation with different usage flags.
3. Burn owns its own wgpu runtime. Exchange via staging buffers unless your Burn version accepts an existing device via `WgpuSetup`. See `dl/src/lib.rs`.
4. WGSL has no f64. Use f32, or fixed-point / Kahan compensation for reductions.
5. All GPU readback is async via `map_async`.

## Core

```rust
use patina_core::{GpuBuf, GpuContext};

let ctx = GpuContext::new(None).await;
let buf = GpuBuf::<f32>::from_slice(&ctx, &[1.0, 2.0, 3.0, 4.0], wgpu::BufferUsages::STORAGE);
let values: Vec<f32> = buf.read(&ctx).await;
```

`GpuContext::new` creates one `Instance` / `Device` / `Queue`. `GpuContext::from_instance` reuses an existing instance when a surface already owns one. `GpuBuf<T>` owns one `wgpu::Buffer` plus its length.

## Compute — `patina-compute`

### Column

Arrow-style columnar handle. f32 first, u32 for indices / labels. The buffer is a `GpuBuf`, so it can be passed to `gfx3d` or `dl` without a CPU copy.

```rust
use patina_compute::{Column, Kernels};

let col = Column::from_vec(&ctx, &[1.0, 2.0, 3.0, 4.0]);
let k = Kernels::new(&ctx);
assert_eq!(col.len(), 4);
assert!(!col.is_empty());
let sum = col.sum(&ctx, &k).await;       // GPU reduction
let mean = col.mean(&ctx, &k).await;     // 2.5
let min = col.min(&ctx).await;           // 1.0, one readback
let max = col.max(&ctx).await;           // 4.0
let var = col.variance(&ctx, &k).await;  // population variance
let std = col.std(&ctx, &k).await;
let hist: GpuBuf<u32> = col.histogram(&ctx, &k, 10, 0.0, 5.0);
let values: Vec<f32> = col.to_vec(&ctx).await;
let zeros = Column::zeros(&ctx, 128);
```

| Method | Notes |
|---|---|
| `Column::from_vec(ctx, &[f32])` | Upload, `STORAGE` usage |
| `Column::zeros(ctx, len)` | Zero-filled column |
| `len()`, `is_empty()` | Length from the `GpuBuf`, no GPU call |
| `to_vec(ctx).await` | One readback, for stats / debugging, not per-frame |
| `sum(ctx, k).await`, `mean(ctx, k).await` | GPU reduction via `Kernels::sum` |
| `min(ctx).await`, `max(ctx).await` | One readback |
| `variance(ctx, k).await`, `std(ctx, k).await` | Population variance, one readback + GPU mean |
| `histogram(ctx, k, bins, min, max)` | Returns `GpuBuf<u32>`, GPU kernel |

### Kernels

One struct owns all compute pipelines. Construct once per `GpuContext`, reuse everywhere.

```rust
use patina_compute::Kernels;
use patina_core::GpuBuf;

let k = Kernels::new(&ctx);
let sum = k.sum(&ctx, &col.buf).await;
let c: GpuBuf<f32> = k.matmul(&ctx, &a.buf, 2, 3, &b.buf, 4);
let hist: GpuBuf<u32> = k.histogram(&ctx, &col.buf, 10, 0.0, 1.0);
let assign: GpuBuf<u32> = k.kmeans_assign(&ctx, &points.buf, n, d, &centroids.buf, k_clusters);
let out: GpuBuf<f32> = k.dense(&ctx, &x.buf, 1, 784, &w.buf, 128, &b.buf, true);
```

| Method | Shape | Notes |
|---|---|---|
| `sum(ctx, col)` | `n -> 1` | Tree reduction, `256` per workgroup |
| `matmul(ctx, a, a_rows, a_cols, b, b_cols)` | `(m x k) * (k x n) -> (m x n)` | Tiled `16x16`, row-major f32 |
| `histogram(ctx, col, bins, min, max)` | `n -> bins` | Atomic adds, values outside `[min, max]` clamp to edge bins |
| `kmeans_assign(ctx, points, n, d, centroids, k)` | `(n x d), (k x d) -> (n)` | One Lloyd assignment step, WGSL `kmeans_assign` |
| `dense(ctx, a, m, k, b, n, bias, relu)` | `(m x k) * (k x n) + bias -> (m x n)` | Fused bias + optional ReLU, used by `KernelMlp` |

### KernelMlp — trainable MLP

The only MLP that trains. `input -> Linear -> ReLU -> Linear -> logits`. Forward on the GPU via `Kernels::dense`, backward + SGD on the CPU from exact backprop for this architecture. Runs natively and on web.

```rust
use patina_compute::{Dataset, KernelMlp, KernelMlpConfig, Kernels};

let config = KernelMlpConfig::new(784, 128, 10, 0.1, 42)?;
let mut model = KernelMlp::new(config);
let dataset = Dataset::from_csv("0.1,0.2,0\n0.9,0.8,1\n", 2, 2)?;
// or: Dataset::new(xs, ys, input_dim, num_classes)?
// or: Dataset::synthetic_block(input_dim, num_classes, samples_per_class)?
let (train, test) = dataset.split(0.8);
let history = model.train(&ctx, &k, &train, 50).await?;
println!("loss {} -> {}", history.first_loss().unwrap(), history.last_loss().unwrap());
let logits = model.forward(&ctx, &k, &[0.1, 0.2]).await?;
let pred = model.predict(&ctx, &k, &[0.1, 0.2]).await?;
let acc = model.accuracy(&ctx, &k, &test).await?;
model.set_learning_rate(0.05)?;
model.set_weights(weights)?;
```

| Type / Method | Notes |
|---|---|
| `KernelMlpConfig::new(input, hidden, output, lr, seed)` | Validated: dims > 0, `lr` in `(0, 1)` |
| `KernelMlpConfig::mnist(lr)` | `784 -> 128 -> 10`, fixed seed |
| `KernelMlp::new(config)` | Deterministic xorshift init in `[-0.05, 0.05]` |
| `KernelMlp::with_weights(config, weights)` | Validated lengths + finiteness |
| `forward(ctx, k, input)` | Logits, `output_dim`, no argmax |
| `predict(ctx, k, input)` | Argmax of `forward` |
| `accuracy(ctx, k, dataset)` | Fraction correct |
| `train(ctx, k, dataset, epochs)` | Per-sample SGD, returns `TrainingHistory { losses }` |
| `TrainingHistory::losses()`, `first_loss()`, `last_loss()`, `improved()` | Mean cross-entropy per epoch |
| `Dataset::new(xs, ys, input_dim, num_classes)` | Validated: lengths, finiteness, labels |
| `Dataset::from_csv(text, input_dim, num_classes)` | One row per line, `x1,...,xN,label`, `#` comments skipped |
| `Dataset::split(train_ratio)` | Deterministic, no shuffle, `(train, test)` |
| `Dataset::synthetic_block(...)` | Documented synthetic demo, not MNIST |
| `Dataset::sample(i)`, `label_counts()`, `n_samples()` | Accessors |
| `KernelMlpWeights::{random, zeros, validate}` | Lengths always checked against config |
| `KernelMlpError` | `InvalidConfig`, `InvalidDataset`, `InvalidInput`, `InvalidLabel`, `NonFinite`, `EmptyDataset`, `InvalidEpochs`. No panics on user input. |

Naming is the distinction: if it says `Kernel`, it trains. If it says `Burn`, it only infers. There is no generic `Mlp` type.

## DL — `patina-dl`

### BurnMlp — inference-only (native)

Wraps Burn `Linear` layers. `infer` / `predict` only. Never `train`, never `forward`. Native only, because Burn owns its own wgpu / CubeCL runtime.

```rust
use patina_dl::{BurnMlp, BurnMlpConfig, BurnWeights};

let config = BurnMlpConfig::new(784, 128, 10)?;
let burn = BurnMlp::from_kernel_mlp(&device, &kernel_mlp)?;
let logits = burn.infer(&device, &input)?;
let pred = burn.predict(&device, &input)?;
let batch_logits = burn.infer_batch(&device, &inputs, 32)?;
let batch_preds = burn.predict_batch(&device, &inputs, 32)?;
let acc = burn.accuracy(&device, &inputs, &labels, 32)?;
```

| Method | Notes |
|---|---|
| `BurnMlp::new(device, config)` | Burn default init, not trained weights |
| `BurnMlp::from_weights(device, config, weights)` | Kernel layout `[in, out]` in, transposed to Burn `[out, in]` internally |
| `BurnMlp::from_kernel_mlp(device, kernel)` | Canonical bridge: train on `KernelMlp`, infer on `BurnMlp` |
| `config()`, `weights()` | `weights()` returns kernel layout `[in, out]`, round-trips |
| `infer(device, input)` | One input, logits |
| `infer_batch(device, inputs, batch)` | `batch * input_dim -> batch * output_dim` |
| `predict(device, input)` | Argmax of `infer` |
| `predict_batch(device, inputs, batch)` | One class per row |
| `accuracy(device, inputs, labels, batch)` | Fraction correct |
| `BurnMlpConfig::from_kernel_config(config)` | Drops `lr` / `seed`, keeps dims |
| `BurnWeights::{validate, from_kernel_weights, to_kernel_weights}` | Same layout as `KernelMlpWeights`, transfer is a clone |

### Tensor2 — shared-buffer tensor

```rust
use patina_dl::Tensor2;

let a = Tensor2::from_vec(&ctx, &[1.0, 2.0, 3.0, 4.0], 2, 2);
let z = Tensor2::zeros(&ctx, 2, 2);
assert_eq!(a.shape(), (2, 2));
let c = a.matmul(&ctx, &k, &b);
let t = a.transpose(&ctx).await; // CPU transpose, one readback, documented
let v: Vec<f32> = a.to_vec(&ctx).await;
```

| Method | Notes |
|---|---|
| `Tensor2::from_vec(ctx, data, rows, cols)` | Row-major, `STORAGE` usage |
| `Tensor2::zeros(ctx, rows, cols)` | Zero-filled |
| `shape()`, `len()`, `is_empty()` | No GPU call |
| `matmul(ctx, k, other)` | Via `Kernels::matmul`, same buffer can feed `gfx3d` |
| `transpose(ctx).await` | One readback + re-upload, not a GPU kernel in v1 |
| `read(ctx).await`, `to_vec(ctx).await` | One readback |

### Bridge

```rust
use patina_dl::tensor_from_gpu_buf;

let tensor = tensor_from_gpu_buf(&ctx, &gpu_buf, 2, 2, &device).await;
```

`tensor_from_gpu_buf` copies via readback in v1. If Burn and patina share one wgpu version and `WgpuSetup` accepts your device, replace with zero-copy.

## Gfx3d — `patina-gfx3d`

### Camera

```rust
use patina_gfx3d::Camera;
use glam::Vec3;

let cam = Camera::look_at(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, 16.0 / 9.0);
let cam = Camera::perspective(0.785, 16.0 / 9.0, 0.1, 100.0);
let cam = Camera::orbit(Vec3::ZERO, 0.5, 0.3, 5.0, 16.0 / 9.0);
let cam = Camera::new(eye, target, up, fov_y, aspect, near, far);
let view = cam.view();
let proj = cam.projection();
let view_proj = cam.view_proj();
let cam = cam.with_aspect(4.0 / 3.0);
```

| Method | Notes |
|---|---|
| `Camera::new(eye, target, up, fov_y, aspect, near, far)` | Full control |
| `Camera::look_at(eye, target, aspect)` | Up `+Y`, FOV 45 deg, near `0.1`, far `100` |
| `Camera::perspective(fov_y, aspect, near, far)` | Eye `(0, 0, 3)`, target origin |
| `Camera::orbit(target, azimuth, elevation, distance, aspect)` | Elevation clamped to `(-89deg, 89deg)`, up never flips |
| `view()`, `projection()`, `view_proj()` | Right-handed, `glam` `Mat4`, column-major `[[f32; 4]; 4]` |
| `with_aspect(aspect)` | Builder, for resize |

### Vertex, Instance, Mesh

```rust
use patina_gfx3d::{Instance, Mesh, Vertex};

let v = Vertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]);
let inst = Instance::identity([1.0, 0.0, 0.0, 1.0]);
let inst = Instance::translated(1.0, 0.0, 0.0, [0.25, 0.65, 0.95, 1.0]);
let inst = Instance::scaled(2.0, [1.0, 1.0, 1.0, 1.0]);
let inst = Instance::with_model(model, [1.0, 1.0, 1.0, 1.0]).with_color([0.0, 1.0, 0.0, 1.0]);

let tri = Mesh::triangle(&ctx);
let quad = Mesh::quad(&ctx);
let cube = Mesh::cube(&ctx);
let custom = Mesh::upload(&ctx, &vertices, &indices);
```

| Type / Method | Notes |
|---|---|
| `Vertex { pos: [f32; 3], normal: [f32; 3], uv: [f32; 2] }` | `Pod` + `Zeroable`, `Vertex::new(pos, normal, uv)` |
| `Instance { model: [[f32; 4]; 4], color: [f32; 4] }` | `Pod` + `Zeroable`, per-instance model + color |
| `Mesh::upload(ctx, vertices, indices)` | `VERTEX` + `INDEX` buffers |
| `Mesh::triangle(ctx)` | Same triangle the web example draws |
| `Mesh::quad(ctx)` | Unit quad `-0.5..0.5`, 2 triangles |
| `Mesh::cube(ctx)` | Unit cube `-0.5..0.5`, 24 verts, correct face normals, 36 indices |

### Renderer

```rust
use patina_gfx3d::Renderer;

let mut renderer = Renderer::new(ctx.clone(), surface_format, 960, 540);
renderer.set_camera_from(&cam);
renderer.set_camera(cam.view_proj(), [0.0, 0.0, 3.0]);
renderer.set_clear_color(wgpu::Color { r: 0.05, g: 0.06, b: 0.09, a: 1.0 });
renderer.resize(1280, 720);
let (w, h) = renderer.size();
renderer.render(&view, &[(&mesh, &instance_buf, 1)]);
```

| Method | Notes |
|---|---|
| `Renderer::new(ctx, surface_format, width, height)` | Blinn-Phong `mesh.wgsl`, depth `Depth24Plus`, instanced |
| `set_camera(view_proj, eye)` | Writes camera UBO |
| `set_camera_from(&Camera)` | Same as `set_camera(cam.view_proj(), cam.eye)` |
| `set_clear_color(color)`, `clear_color()` | Default `BLACK`, for backward compat |
| `resize(w, h)`, `size()` | Rebuilds depth texture, stores size, ignores `0` |
| `render(target, draws)` | `draws: &[(&Mesh, &Buffer, instance_count)]`, one render pass |

## Web — `patina-web`

Wasm-bindgen glue only. No Burn on web.

```js
import init, { init as patina_init, gpu_sum, kmeans_step, KernelMlpModel, render_scene } from "./pkg/patina_web.js";

await init();
await patina_init("canvas");
await gpu_sum(new Float32Array([1, 2, 3, 4])); // 10
await kmeans_step(points, centroids, n, d, k); // assignments
const model = KernelMlpModel.create(784, 128, 10, 0.1);
await model.train(xs, ys, 50); // losses
await model.forward(x); // logits
await model.predict(x); // class
await model.accuracy(xs, ys);
```

`KernelMlpModel::create` is the fallible factory, because wasm-bindgen constructors cannot return `Result`. `train` validates via `Dataset::new`. Weights stay in the model; `w1()`, `b1()`, `w2()`, `b2()` expose them as separate arrays for persistence.

`render_scene(mesh_kind, azimuth, elevation, distance, spin, r, g, b, instance_count, layout, clear_r, clear_g, clear_b)` is the full 3D entry: mesh 0 = triangle, 1 = quad, 2 = cube; orbit camera via `Camera::orbit`; 1..64 instances in single / grid / ring layout. `render_triangle(angle)` is a backward-compatible wrapper for the single-triangle demo.

Full-featured examples: `examples/dataset.js` is the shared parser (CSV with optional header + string labels, delimiter auto-detect, JSON). MLP and k-means each keep a library of up to 20 loaded datasets, switchable by radio, with per-dataset stats + preview. MLP adds split (shuffle, seed 42), scaling (fit on train only), hidden / lr / epochs, loss curve, train + test accuracy, confusion matrix, per-class accuracy, predict one row, predict test rows, weights download / upload. K-means adds k 2..10, k-means++ / first-k / random init, run 1 / N / to convergence, inertia, centroids table, assignments + centroids CSV export. Triangle adds mesh / instances / layout / color / spin / orbit / background / presets, drag to orbit, scroll to zoom.

## Scripts

```sh
./scripts/build.sh       # native check + wasm build
./scripts/build-wasm.sh  # wasm only, writes examples/pkg
./scripts/build-native.sh# native check only
./scripts/run-native.sh  # cargo run -p patina-native
./scripts/serve.sh       # serve examples on :8000
./scripts/dev.sh         # build wasm + serve (most common for web work)
```

## Layout

```text
engine/crates/core    # GpuContext, GpuBuf, buffer pool, WGSL loader, job graph
engine/crates/compute # Column, Kernels, Dataset, KernelMlp (trainable)
engine/crates/dl      # BurnMlp (inference-only), Tensor2, staging bridge
engine/crates/gfx3d   # Camera, Mesh, Instance, Renderer
engine/crates/web     # wasm-bindgen glue, KernelMlpModel, kmeans_step, gpu_sum
engine/crates/native  # winit app for debugging
examples/             # triangle, kmeans, mlp demos (dark mode, shared style.css)
assets/               # hero.png, favicon.png
scripts/              # build, serve, dev
```

## GitHub Pages

Examples are servable via Pages with no extra config beyond turning Pages on. Push to `main`, the `Pages` workflow in `.github/workflows/pages.yml` builds wasm to `examples/pkg`, then uploads `examples/` as the site root. Enable it once: repo Settings -> Pages -> Build and deployment -> Source: GitHub Actions. URL is `https://<user>.github.io/patina/` with hub at `/`, 3D at `/triangle/`, K-means at `/kmeans/`, MLP at `/mlp/`. All links in examples are relative (`../pkg/`, `../style.css`), so the same files work locally via `python3 examples/serve.py` and on Pages. `examples/.nojekyll` keeps files starting with `_` from being ignored by Jekyll.
