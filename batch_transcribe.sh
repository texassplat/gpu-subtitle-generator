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
# Usage: ./batch_transcribe.sh <directory> [model_size] [language] [audio_track]
# Examples:
#   ./batch_transcribe.sh "/mnt/z/TV Shows/Season 1"
#   ./batch_transcribe.sh "/mnt/z/TV Shows/Season 1" large
#   ./batch_transcribe.sh "/mnt/z/TV Shows/Season 1" large en       # Auto-select English track
#   ./batch_transcribe.sh "/mnt/z/TV Shows/Season 1" large en 1     # Force track 1 for all files
python batch_srt.py "$@"