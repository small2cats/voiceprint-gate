#!/usr/bin/env bash
set -euo pipefail

MODELS_DIR="${HOME}/.local/share/voiceprint-gate/models"
mkdir -p "${MODELS_DIR}"

SILERO_URL="https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
CAMPPLUS_URL="https://huggingface.co/bitsydarel/campplus-onnx/resolve/main/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"

echo "[*] Downloading Silero VAD ONNX -> ${MODELS_DIR}/silero_vad.onnx"
curl -fL --progress-bar "${SILERO_URL}" -o "${MODELS_DIR}/silero_vad.onnx"

echo "[*] Downloading 3D-Speaker CAM++ ONNX -> ${MODELS_DIR}/campplus.onnx"
curl -fL --progress-bar "${CAMPPLUS_URL}" -o "${MODELS_DIR}/campplus.onnx"

ls -lh "${MODELS_DIR}/silero_vad.onnx" "${MODELS_DIR}/campplus.onnx"
echo "[+] ONNX weights ready."
