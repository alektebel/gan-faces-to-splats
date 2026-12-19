#!/usr/bin/env bash
# faces/*.png -> splats/<name>.ply (+ _input.png, _camera.json). Extra flags pass through, e.g. --steps 25
cd "$(dirname "$0")" && mkdir -p splats
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m idol.sample --image faces/ --mode real --out splats "$@"
