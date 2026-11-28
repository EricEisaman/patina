#!/bin/sh
set -e
cd "$(dirname "$0")/.."
cargo check --workspace
echo "Native check OK"
