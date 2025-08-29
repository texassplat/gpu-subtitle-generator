#!/usr/bin/env python3
import sys
import os

# Set up CUDA library paths
import site
site_packages = site.getsitepackages()[0] if site.getsitepackages() else ""
if not site_packages:
    import pathlib
    venv_path = pathlib.Path(sys.executable).parent.parent
    site_packages = str(venv_path / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")

cudnn_path = os.path.join(site_packages, "nvidia", "cudnn", "lib")
if os.path.exists(cudnn_path):
    current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if cudnn_path not in current_ld_path:
        os.environ["LD_LIBRARY_PATH"] = f"{cudnn_path}:{current_ld_path}" if current_ld_path else cudnn_path
    print(f"✓ cuDNN path added: {cudnn_path}")

import torch
from faster_whisper import WhisperModel

print("\n=== CUDA & cuDNN Check ===")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

print("\n=== Testing Whisper Model Load ===")
try:
    model = WhisperModel("tiny", device="cuda" if torch.cuda.is_available() else "cpu", 
                        compute_type="float16" if torch.cuda.is_available() else "int8")
    print("✓ Whisper model loaded successfully!")
    print("\nYour system is ready for GPU-accelerated transcription!")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    print("\nPlease check your installation.")