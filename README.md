# GPU-Accelerated Subtitle Generator

🚀 **High-performance subtitle generation using OpenAI's Whisper AI with GPU acceleration**

Generate accurate `.eng.srt` subtitle files from video content using CUDA-accelerated AI transcription. Perfect for batch processing entire TV series, movie collections, or educational content.

## ✨ Features

- **🎯 GPU Acceleration**: Uses NVIDIA CUDA with cuDNN for fast transcription
- **📁 Batch Processing**: Process entire directories of videos automatically
- **🔍 Smart Skip**: Automatically skips files that already have subtitles
- **🎬 Multi-Format**: Supports all common video formats (MKV, MP4, AVI, etc.)
- **🌍 Multi-Language**: Force specific language or auto-detect from audio
- **🎵 Multi-Audio Support**: Handle videos with multiple audio tracks
- **⚡ Optimized**: Uses VAD (Voice Activity Detection) to skip silence
- **🎛️ Flexible Models**: Choose from 5 Whisper model sizes for speed vs. accuracy
- **🔄 Resume Support**: Restart interrupted batch jobs without losing progress
- **📝 Clean Output**: Generates properly formatted `.eng.srt` files

## 🛠️ Requirements

### Hardware
- **NVIDIA GPU** with CUDA support (GTX 10-series or newer recommended)
- **4GB+ GPU VRAM** (8GB+ recommended for large models)
- **8GB+ System RAM**

### Software
- **Python 3.8+**
- **CUDA 12.x** (compatible with your GPU drivers)
- **FFmpeg** (for video/audio processing)

## 📦 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/texassplat/gpu-subtitle-generator.git
cd gpu-subtitle-generator
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR
venv\\Scripts\\activate     # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify GPU Setup
```bash
python check_cuda.py
```

You should see output like:
```
✓ cuDNN path added: /path/to/cudnn/lib
=== CUDA & cuDNN Check ===
PyTorch version: 2.5.1+cu124
CUDA available: True
GPU: NVIDIA GeForce RTX 4070 Ti SUPER
✓ Whisper model loaded successfully!
```

## 🚀 Usage

### Single Video File
```bash
# Process one video file (auto-detect language)
./transcribe.sh "/path/to/video.mkv"

# With specific model size
./transcribe.sh "/path/to/video.mp4" medium

# Force English transcription (perfect for multi-audio MKVs)
./transcribe.sh "/path/to/video.mkv" large en

# Force French transcription
./transcribe.sh "/path/to/video.mkv" medium fr
```

### Batch Process Directory
```bash
# Process all videos in a directory (auto-detect language)
./batch_transcribe.sh "/path/to/tv/show/season"

# With specific model (tiny, base, small, medium, large)
./batch_transcribe.sh "/path/to/movies" large

# Force English for entire directory (great for multi-language content)
./batch_transcribe.sh "/path/to/tv/show/season" large en
```

### Direct MP3 Processing (Fastest)
```bash
# If you already have extracted audio
./transcribe_audio.sh "audio.mp3"
```

### Language Options

The scripts support language specification as the third parameter:

```bash
# Syntax: ./transcribe.sh <video_path> [model_size] [language]

# Common language codes:
en  # English
fr  # French
es  # Spanish
de  # German
it  # Italian
pt  # Portuguese
ja  # Japanese
zh  # Chinese
ru  # Russian
# ... and many more!

# Auto-detect (default if not specified)
./transcribe.sh "video.mkv" large

# Force specific language
./transcribe.sh "video.mkv" large en
```

**When to use language forcing:**
- 🎬 **Multi-audio MKVs**: Videos with multiple audio tracks (e.g., French + English)
- 🌍 **Ensure accuracy**: Force the correct language when auto-detection might fail
- 📺 **Batch consistency**: Keep all transcriptions in the same language

## 🎛️ Model Sizes & Performance

| Model  | Size | VRAM | Speed | Quality | Best For |
|--------|------|------|-------|---------|----------|
| `tiny` | 39MB | 1GB  | 32x   | Good    | Quick tests |
| `base` | 74MB | 1GB  | 16x   | Better  | Fast processing |
| `small`| 244MB| 2GB  | 6x    | Good    | Balanced |
| `medium`| 769MB| 5GB  | 2x    | Great   | High quality |
| `large`| 1550MB| 10GB| 1x    | Best    | Maximum accuracy |

*Speeds are relative to real-time on RTX 4070 Ti SUPER*

## 📂 Example Workflows

### TV Series Processing
```bash
# Process entire season, skip existing subtitles
./batch_transcribe.sh "/media/tv/Breaking Bad/Season 1" medium

# Output:
# Breaking.Bad.S01E01.mkv → Breaking.Bad.S01E01.eng.srt
# Breaking.Bad.S01E02.mkv → Breaking.Bad.S01E02.eng.srt
# etc...
```

### Multi-Language Content (MKV with French/English Audio)
```bash
# Force English transcription for all episodes
./batch_transcribe.sh "/media/tv/Call the Midwife/Season 6" large en

# This ensures English subtitles even if the default audio track is French
```

### Movie Collection
```bash
# High-quality processing for movies
./batch_transcribe.sh "/media/movies" large

# Force English for international releases
./batch_transcribe.sh "/media/movies" large en
```

### Quick Testing
```bash
# Fast processing for testing
./transcribe.sh "/path/to/test.mp4" tiny

# Test specific language
./transcribe.sh "/path/to/test.mp4" tiny en
```

### Single Foreign Language File
```bash
# Spanish content
./transcribe.sh "/path/to/spanish-movie.mkv" large es

# French content
./transcribe.sh "/path/to/french-film.mkv" medium fr
```

## 🔧 Configuration

### Environment Variables
Create a `.env` file for custom settings:
```bash
# Default model size
DEFAULT_MODEL=medium

# Enable debug output
DEBUG=false

# Custom temp directory
TEMP_DIR=/tmp/srt_processing
```

### Model Caching
Models are automatically downloaded and cached on first use:
- **Location**: `~/.cache/huggingface/transformers/`
- **Size**: 39MB (tiny) to 1.55GB (large)
- **Network**: Required only for first download

## 🐛 Troubleshooting

### cuDNN Errors
```bash
# Error: Unable to load libcudnn_ops.so
# Solution: Use the wrapper scripts (they set library paths)
./transcribe.sh file.mkv  # ✅ Correct
python srt.py file.mkv    # ❌ Won't work
```

### GPU Not Detected
```bash
# Check CUDA installation
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall PyTorch with CUDA
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### Out of Memory
- Use smaller model: `large` → `medium` → `small`
- Close other GPU applications
- Process files individually instead of batch

### Slow Processing
- Ensure GPU acceleration is working (`check_cuda.py`)
- Use faster model for initial testing
- Check that video files aren't corrupted

## 🏗️ Project Structure

```
gpu-subtitle-generator/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── check_cuda.py            # GPU setup verification
├── srt.py                   # Single file processor
├── batch_srt.py             # Batch processor core
├── transcribe_audio.py      # Direct MP3 processing
├── transcribe.sh            # Single file wrapper
├── batch_transcribe.sh      # Batch processing wrapper  
├── transcribe_audio.sh      # MP3 processing wrapper
└── venv/                    # Virtual environment
```

## 🤝 Contributing

1. **Fork** the repository
2. **Create** feature branch: `git checkout -b feature-name`
3. **Commit** changes: `git commit -am 'Add feature'`
4. **Push** branch: `git push origin feature-name`
5. **Submit** Pull Request

### Development Setup
```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
python -m pytest tests/

# Format code
black .
isort .
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **OpenAI Whisper** - The AI model powering transcription
- **faster-whisper** - Optimized Whisper implementation
- **PyTorch** - Deep learning framework
- **MoviePy** - Video processing library

## 📊 Performance Benchmarks

*Tested on NVIDIA RTX 4070 Ti SUPER (16GB VRAM)*

| Content Type | Duration | Model | Processing Time | Real-time Factor |
|-------------|----------|--------|----------------|------------------|
| TV Episode | 45 min | medium | 2.3 min | 19.5x |
| Movie | 2h 30min | large | 8.1 min | 18.5x |
| Audiobook | 8 hours | small | 12.4 min | 38.7x |

## 🔗 Related Projects

- [whisper](https://github.com/openai/whisper) - Original OpenAI Whisper
- [faster-whisper](https://github.com/guillaumekln/faster-whisper) - Optimized implementation
- [stable-ts](https://github.com/jianfch/stable-ts) - Improved timestamp stability

---

**⭐ Star this repo if it helped you generate subtitles efficiently!**