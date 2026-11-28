#!/bin/sh
set -e
cd "$(dirname "$0")/.."
rustup target add wasm32-unknown-unknown 2>/dev/null || true
wasm-pack build --target web --release --out-dir examples/pkg engine/crates/web
# Also copy to web/www/pkg for the single-page demo in patina-web
mkdir -p engine/crates/web/www/pkg
cp -r examples/pkg/* engine/crates/web/www/pkg/ 2>/dev/null || true
echo "Wasm build OK -> examples/pkg"
