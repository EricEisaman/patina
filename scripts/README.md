# scripts

One command each. Run from repo root.

```
./scripts/build.sh       # native check + wasm build to examples/pkg
./scripts/build-wasm.sh  # wasm only
./scripts/build-native.sh# native check only
./scripts/run-native.sh  # cargo run -p patina-native
./scripts/serve.sh       # serve examples/ on http://127.0.0.1:8000/examples/
./scripts/dev.sh         # build wasm + serve (most common for web work)
```

Prereqs: Rust, wasm32-unknown-unknown target, wasm-pack, Python 3.
