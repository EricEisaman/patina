#!/bin/sh
set -e
cd "$(dirname "$0")/.."
echo "Serving http://127.0.0.1:8000/examples/"
echo "Press Ctrl+C to stop."
python3 examples/serve.py
