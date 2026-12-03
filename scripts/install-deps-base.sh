#!/usr/bin/env bash
# Base build dependencies for llama.cpp (Debian/Ubuntu).
# Covers compilers, cmake, ninja, git, and libcurl/ssl for the optional curl feature.
set -euo pipefail

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    git \
    pkg-config \
    libcurl4-openssl-dev \
    libssl-dev

echo "Base dependencies installed."
cmake --version | head -1
ninja --version
