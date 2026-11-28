#!/bin/sh
set -e
cd "$(dirname "$0")/.."
./scripts/build-wasm.sh
./scripts/serve.sh
