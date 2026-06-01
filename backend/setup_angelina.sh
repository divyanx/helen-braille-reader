#!/bin/bash
# Sets up AngelinaReader (Ovodov RetinaNet) for CPU inference inside the backend venv.
# Attribution: https://github.com/IlyaOvodov/AngelinaReader (reused: RetinaNet engine + weights)
set -e
cd "$(dirname "$0")"
ROOT="$(pwd)"
VENV="$ROOT/.venv"
VENDOR="$ROOT/vendor"
mkdir -p "$VENDOR"

echo "=== [1/4] Installing PyTorch (CPU) + deps ==="
"$VENV/bin/pip" install --quiet \
  torch torchvision \
  opencv-python-headless numpy scipy \
  || { echo "PIP_TORCH_FAILED"; exit 11; }

echo "=== [2/4] Cloning AngelinaReader ==="
if [ ! -d "$VENDOR/AngelinaReader/.git" ]; then
  git clone --depth 1 --recurse-submodules \
    https://github.com/IlyaOvodov/AngelinaReader.git \
    "$VENDOR/AngelinaReader" || { echo "CLONE_FAILED"; exit 12; }
fi

echo "=== [3/4] Downloading model weights ==="
W="$VENDOR/AngelinaReader/weights"
mkdir -p "$W"
if [ ! -s "$W/model.t7" ]; then
  curl -fL --retry 3 -o "$W/model.t7" \
    http://ovdv.ru/files/retina_chars_eced60.clr.008 \
    || { echo "WEIGHTS_DOWNLOAD_FAILED"; exit 13; }
fi
ls -la "$W"

echo "=== [4/4] Listing inference entrypoints ==="
find "$VENDOR/AngelinaReader" -name "infer_retinanet.py" -o -name "local_config.py" | head
echo "ANGELINA_SETUP_DONE"
