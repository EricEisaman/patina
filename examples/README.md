# examples

Static demos. They load the same wasm build from `patina-web`.

Build once from repo root:
```
./examples/build.sh
# or manually:
wasm-pack build --target web --release --out-dir "$PWD/examples/pkg" engine/crates/web  # absolute out-dir, see scripts/build-wasm.sh
```

Serve from repo root (COOP/COEP headers needed only if you enable threads):
```
python3 examples/serve.py
# open http://localhost:8000/examples/
```

Layout:
```
examples/index.html      # hub, links to all demos
examples/triangle/       # gfx3d: triangle + camera + instancing
examples/kmeans/         # compute: k-means on GPU, rendered as points
examples/mlp/            # dl: Burn MLP forward pass
examples/pkg/            # wasm-pack output (gitignored, built)
examples/serve.py        # dev server with COOP/COEP headers
examples/build.sh        # one-command wasm build
```
