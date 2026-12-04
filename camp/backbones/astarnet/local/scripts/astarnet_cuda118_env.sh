#!/usr/bin/env bash

export CUDA_HOME="/usr/local/cuda-11.8"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$HOME/miniconda3/envs/astarnet_hrc/bin:$PATH"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCH_CUDA_ARCH_LIST="8.9"

ASTARNET_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TORCH_EXTENSIONS_DIR="$ASTARNET_ROOT/.torch_extensions_cuda118_sm89"

export MAX_JOBS=2
export OMP_NUM_THREADS=4

mkdir -p "$TORCH_EXTENSIONS_DIR"
