#!/bin/bash

# GPU-Accelerated MP3 Transcription Wrapper
# Ensures proper cuDNN library path configuration for GPU acceleration

# Activate virtual environment
source venv/bin/activate

# Find the cuDNN library path dynamically
CUDNN_PATH=$(python -c "import site; print(site.getsitepackages()[0])")/nvidia/cudnn/lib

# Set cuDNN library path for GPU acceleration
export LD_LIBRARY_PATH="$CUDNN_PATH:$LD_LIBRARY_PATH"

echo "🎵 GPU-Accelerated MP3 Transcription"
echo "Using cuDNN from: $CUDNN_PATH"
echo "============================================"

# Run the transcription
python transcribe_audio.py "$@"