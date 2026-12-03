#!/usr/bin/env bash
# Build/runtime dependencies for the OpenVINO backend (Debian/Ubuntu).
#
# Installs the OpenCL headers and loader needed to COMPILE ggml-openvino, plus
# clinfo to verify the device is visible. Without ocl-icd-opencl-dev and
# opencl-headers, `cmake -DGGML_OPENVINO=ON` fails with:
#   Could NOT find OpenCL (missing: OpenCL_LIBRARY OpenCL_INCLUDE_DIR)
#
# NOTE for Gen9/9.5 iGPUs (UHD 630 class): the current Intel compute runtime
# drops support. You also need the "legacy1" driver stack (OpenCL
# libigdrcl_legacy1 + Level Zero libze_intel_gpu_legacy1) so that clinfo shows
# the device and OpenVINO lists GPU. See COOKBOOK.md section 4.1.
set -euo pipefail

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
    ocl-icd-opencl-dev \
    opencl-headers \
    ocl-icd-libopencl1 \
    clinfo \
    libze1

echo "OpenVINO build dependencies installed."
echo "--- OpenCL devices ---"
clinfo 2>/dev/null | grep -E 'Number of platforms|Platform Name|Device Name' || true
echo
echo "If no Intel device appears, install the legacy1 driver stack (COOKBOOK.md 4.1)."
