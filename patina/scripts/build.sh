#!/bin/sh
set -e
cd "$(dirname "$0")/.."
./scripts/build-native.sh
./scripts/build-wasm.sh
echo "Build OK: native + wasm"
