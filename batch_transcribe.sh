#!/bin/bash

# Activate virtual environment
source venv/bin/activate

# Find the cuDNN library path
CUDNN_PATH=$(python -c "import site; print(site.getsitepackages()[0])")/nvidia/cudnn/lib

# Set cuDNN library path
export LD_LIBRARY_PATH="$CUDNN_PATH:$LD_LIBRARY_PATH"

echo "Batch Subtitle Generator with GPU Acceleration"
echo "Using cuDNN from: $CUDNN_PATH"
echo "=============================================="

# Run the batch transcription
python batch_srt.py "$@"