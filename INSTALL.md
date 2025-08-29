# Installation Guide

## System Requirements

### Hardware Requirements
- **NVIDIA GPU** with CUDA Compute Capability 6.0+ (GTX 10-series or newer)
- **4GB+ GPU VRAM** minimum (8GB+ recommended for large models)
- **8GB+ System RAM**
- **10GB+ Free Disk Space** (for model downloads and temporary files)

### Software Requirements
- **Python 3.8+** (Python 3.10+ recommended)
- **NVIDIA GPU Drivers** (Latest recommended)
- **CUDA Toolkit 12.x** (installed via PyTorch)
- **FFmpeg** (for video processing)

## Step-by-Step Installation

### 1. Verify GPU Compatibility

Check if your GPU supports CUDA:
```bash
nvidia-smi
```

You should see your GPU listed with driver information.

### 2. Clone Repository

```bash
git clone https://github.com/texassplat/gpu-subtitle-generator.git
cd gpu-subtitle-generator
```

### 3. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it (Linux/Mac)
source venv/bin/activate

# Or on Windows
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
# Install PyTorch with CUDA support
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# Install other requirements
pip install -r requirements.txt
```

### 5. Install FFmpeg

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install ffmpeg
```

**MacOS (using Homebrew):**
```bash
brew install ffmpeg
```

**Windows:**
- Download from https://ffmpeg.org/download.html
- Add to PATH environment variable

### 6. Verify Installation

```bash
python check_cuda.py
```

Expected output:
```
✓ cuDNN path added: /path/to/cudnn/lib
=== CUDA & cuDNN Check ===
PyTorch version: 2.5.1+cu124
CUDA available: True
GPU: NVIDIA GeForce RTX 4070 Ti SUPER
✓ Whisper model loaded successfully!
```

## Troubleshooting

### CUDA Not Available

**Problem**: `CUDA available: False`

**Solutions**:
1. Update NVIDIA drivers:
   ```bash
   # Ubuntu
   sudo ubuntu-drivers autoinstall
   
   # Or download from nvidia.com
   ```

2. Reinstall PyTorch with CUDA:
   ```bash
   pip uninstall torch torchvision torchaudio
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
   ```

### cuDNN Library Errors

**Problem**: `Unable to load libcudnn_ops.so`

**Solution**: Always use the wrapper scripts:
```bash
# ✅ Correct (uses wrapper)
./transcribe.sh video.mkv

# ❌ Wrong (direct Python call)
python srt.py video.mkv
```

### FFmpeg Not Found

**Problem**: `MoviePy error: ffmpeg not found`

**Solution**: Install FFmpeg and ensure it's in PATH:
```bash
# Test FFmpeg
ffmpeg -version

# If not found, install as per step 5 above
```

### Out of Memory Errors

**Problem**: GPU runs out of memory during processing

**Solutions**:
1. Use smaller model:
   ```bash
   ./transcribe.sh video.mkv small  # instead of large
   ```

2. Close other GPU applications (games, other AI tools)

3. Process files individually instead of batch

### Slow Performance

**Problem**: Processing is slower than expected

**Diagnostics**:
1. Verify GPU acceleration:
   ```bash
   python check_cuda.py
   ```

2. Check GPU usage during processing:
   ```bash
   watch -n 1 nvidia-smi
   ```

3. Try different model sizes for speed vs quality trade-off

## Model Download Information

Models are downloaded automatically on first use:

| Model | Size | Download Time* | Storage |
|-------|------|---------------|---------|
| tiny  | 39MB | ~30 seconds | 39MB |
| base  | 74MB | ~1 minute | 74MB |
| small | 244MB | ~3 minutes | 244MB |
| medium| 769MB | ~10 minutes | 769MB |
| large | 1550MB | ~20 minutes | 1.5GB |

*Download times on 50Mbps connection

Models are cached in: `~/.cache/huggingface/transformers/`

## Uninstallation

To completely remove the project:

```bash
# Deactivate virtual environment
deactivate

# Remove project directory
cd ..
rm -rf gpu-subtitle-generator

# Optional: Remove model cache
rm -rf ~/.cache/huggingface/transformers/
```

## Getting Help

If you encounter issues:

1. Check the [Troubleshooting](#troubleshooting) section above
2. Verify your system meets the [Requirements](#system-requirements)
3. Check existing [GitHub Issues](https://github.com/texassplat/gpu-subtitle-generator/issues)
4. Create a new issue with:
   - Your system specs (GPU, OS, Python version)
   - Output of `python check_cuda.py`
   - Complete error message
   - Steps to reproduce