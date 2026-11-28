# patina

Cargo workspace around one shared wgpu core.

```
engine/crates/core    # GpuContext, GpuBuf, buffer pool, WGSL loader, job graph
engine/crates/gfx3d   # renderer: camera, meshes, materials, instancing
engine/crates/compute # data science kernels: reduce, scan, sort, histogram, matmul, kmeans, PCA
engine/crates/dl      # Burn wrapper + custom Tensor2 for shared-buffer path
engine/crates/web     # wasm-bindgen glue only. Only crate that touches the browser.
engine/crates/native  # winit app for debugging
```

## Build

Native:
```
cargo run -p patina-native
```

Web:
```
./scripts/build-wasm.sh  # writes examples/pkg, copies to engine/crates/web/www/pkg
# serve www/ with COOP/COEP headers if you enable threads
python3 -m http.server -d www 8000
```

## Rules

1. Only `web` depends on wasm-bindgen / web-sys.
2. Share `wgpu::Buffer` handles, not CPU copies. A Column, Tensor2, and vertex buffer can be the same allocation with different usage flags.
3. Burn owns its own wgpu runtime. Exchange via staging buffers unless your Burn version accepts an existing device via WgpuSetup. See `dl/src/lib.rs`.
4. WGSL has no f64. Use f32, or fixed-point / Kahan compensation for reductions.
5. All GPU readback is async via map_async.

## Scripts

```
./scripts/build.sh       # native check + wasm build
./scripts/dev.sh         # build wasm + serve examples on :8000
./scripts/run-native.sh  # cargo run -p patina-native
./scripts/serve.sh       # serve only
```

## Examples

```
./scripts/dev.sh
# open http://127.0.0.1:8000/examples/
```

`examples/index.html` is the hub. `examples/triangle/`, `examples/kmeans/`, `examples/mlp/` are the three module demos.
