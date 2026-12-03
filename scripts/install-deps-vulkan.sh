#!/usr/bin/env bash
# Vulkan build dependencies for llama.cpp on Linux (Debian/Ubuntu).
# Installs the Vulkan loader, Mesa drivers (Intel ANV), shader compiler and SPIR-V headers.
set -euo pipefail

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
    libvulkan-dev \
    vulkan-tools \
    mesa-vulkan-drivers \
    glslc \
    glslang-tools \
    spirv-headers

echo "Vulkan dependencies installed."
echo "--- Detected Vulkan devices ---"
vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverInfo' || true
echo
echo "If you only see 'llvmpipe', the Intel ANV ICD is missing or /dev/dri is not accessible."
