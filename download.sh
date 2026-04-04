#!/bin/bash

# Download EdgeFace ONNX model weights from GitHub releases
# Usage: ./download.sh

BASE_URL="https://github.com/yakhyo/edgeface-onnx/releases/download/weights"

WEIGHTS_DIR="weights"
mkdir -p ${WEIGHTS_DIR}

echo "Downloading model weights..."

# EdgeFace models
echo "Downloading EdgeFace XXS (edgeface_xxs.onnx)..."
curl -L "${BASE_URL}/edgeface_xxs.onnx" -o "${WEIGHTS_DIR}/edgeface_xxs.onnx"

echo "Downloading EdgeFace XS gamma=0.6 (edgeface_xs_gamma_06.onnx)..."
curl -L "${BASE_URL}/edgeface_xs_gamma_06.onnx" -o "${WEIGHTS_DIR}/edgeface_xs_gamma_06.onnx"

echo "Downloading EdgeFace S gamma=0.5 (edgeface_s_gamma_05.onnx)..."
curl -L "${BASE_URL}/edgeface_s_gamma_05.onnx" -o "${WEIGHTS_DIR}/edgeface_s_gamma_05.onnx"

echo "Downloading EdgeFace Base (edgeface_base.onnx)..."
curl -L "${BASE_URL}/edgeface_base.onnx" -o "${WEIGHTS_DIR}/edgeface_base.onnx"

echo "Done! Weights saved to ${WEIGHTS_DIR}/"
ls -lh ${WEIGHTS_DIR}/
