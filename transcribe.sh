#!/bin/bash

# Activate virtual environment
source venv/bin/activate

# Find the cuDNN library path
CUDNN_PATH=$(python -c "import site; print(site.getsitepackages()[0])")/nvidia/cudnn/lib

# Set cuDNN library path
export LD_LIBRARY_PATH="$CUDNN_PATH:$LD_LIBRARY_PATH"

echo "Using cuDNN from: $CUDNN_PATH"

# Run the transcription
# Usage: ./transcribe.sh <video_file> [model_size] [language]
# Example: ./transcribe.sh video.mkv large en
python srt.py "$@"