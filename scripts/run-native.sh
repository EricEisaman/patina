#!/bin/sh
set -e
cd "$(dirname "$0")/.."
cargo run -p patina-native
