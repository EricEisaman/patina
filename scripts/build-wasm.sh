#!/bin/sh
set -e
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
rustup target add wasm32-unknown-unknown 2>/dev/null || true
# wasm-pack resolves --out-dir relative to the crate dir, not the repo root.
# The old relative "examples/pkg" landed at engine/crates/web/examples/pkg,
# so examples/pkg never existed and pages 404ed on patina_web.js.
# Use an absolute out-dir so the output is exactly $ROOT/examples/pkg.
wasm-pack build --target web --release --out-dir "$ROOT/examples/pkg" engine/crates/web
# Fail loudly if the expected file is missing, never silently copy nothing.
test -f "$ROOT/examples/pkg/patina_web.js" || { echo "ERROR: $ROOT/examples/pkg/patina_web.js missing after wasm-pack build"; exit 1; }
# Also copy to web/www/pkg for the single-page demo in patina-web
mkdir -p engine/crates/web/www/pkg
cp "$ROOT/examples/pkg/"* engine/crates/web/www/pkg/
# Shared stylesheet for the www demo. Fail loudly if missing, same as pkg.
test -f "$ROOT/examples/style.css" || { echo "ERROR: $ROOT/examples/style.css missing"; exit 1; }
cp "$ROOT/examples/style.css" engine/crates/web/www/style.css
# Shared favicon for the www demo. Fail loudly if missing, same as pkg.
test -f "$ROOT/examples/favicon.png" || { echo "ERROR: $ROOT/examples/favicon.png missing"; exit 1; }
cp "$ROOT/examples/favicon.png" engine/crates/web/www/favicon.png
echo "Wasm build OK -> examples/pkg"
