#!/usr/bin/env python3
"""
GPU-Accelerated Single Video Subtitle Generator

This script generates .eng.srt subtitle files from individual video files using 
OpenAI's Whisper AI model with NVIDIA GPU acceleration.

Features:
- Automatic GPU/CPU detection and optimization
- High-quality AI transcription with Whisper
- Voice Activity Detection (VAD) for efficiency
- Proper SRT timestamp formatting
- Automatic audio extraction from video files
- Cleanup of temporary files

Usage:
    python srt.py "/path/to/video.mkv"
    
Requirements:
- NVIDIA GPU with CUDA support (recommended)
- Python 3.8+
- See requirements.txt for dependencies

Author: Created for efficient subtitle generation
License: MIT
"""

import sys
import os
from pathlib import Path

# === CUDA SETUP ===
# Critical: cuDNN library path must be set BEFORE importing PyTorch/Whisper
# This section dynamically finds and configures the cuDNN path for GPU acceleration

import site
site_packages = site.getsitepackages()[0] if site.getsitepackages() else ""

if not site_packages:
    # Fallback for virtual environments
    import pathlib
    venv_path = pathlib.Path(sys.executable).parent.parent
    site_packages = str(venv_path / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")

# Add cuDNN library path to system library path
cudnn_path = os.path.join(site_packages, "nvidia", "cudnn", "lib")
if os.path.exists(cudnn_path):
    current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if cudnn_path not in current_ld_path:
        os.environ["LD_LIBRARY_PATH"] = f"{cudnn_path}:{current_ld_path}" if current_ld_path else cudnn_path

# === IMPORTS ===
# Import AI and video processing libraries after CUDA setup
from moviepy import VideoFileClip
from faster_whisper import WhisperModel
import datetime
import torch

def convert_seconds_to_srt_time_format(seconds):
    """
    Converts a time in seconds to the SRT time format (HH:MM:SS,mmm).
    
    SRT format requires timestamps in the format: HH:MM:SS,mmm
    where HH=hours, MM=minutes, SS=seconds, mmm=milliseconds
    
    Args:
        seconds (float): Time in seconds (can include decimal for milliseconds)
        
    Returns:
        str: Formatted timestamp string (e.g., "01:23:45,678")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds_int = int(seconds % 60)
    milliseconds = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds_int:02d},{milliseconds:03d}"

def generate_srt_from_video(video_path, model_size="medium", language=None):
    """
    Main function: Transcribes a video file and generates an SRT subtitle file.

    Process:
    1. Validates the input video file
    2. Detects GPU/CPU and configures Whisper model accordingly
    3. Extracts audio from video using MoviePy
    4. Transcribes audio using Whisper with VAD filtering
    5. Formats transcription into SRT format with timestamps
    6. Saves .eng.srt file alongside the original video
    7. Cleans up temporary audio file

    Args:
        video_path (str): Full path to the input video file
        model_size (str): Whisper model size - "tiny", "base", "small", "medium", "large"
                         Larger models = better accuracy but slower processing
        language (str): Language code (e.g., "en", "fr", "es") or None for auto-detection

    Returns:
        None: Creates .eng.srt file as side effect

    Performance Notes:
        - GPU acceleration provides 10-30x speedup over CPU
        - VAD filtering skips silent portions for faster processing
        - Medium model provides good balance of speed vs accuracy
    """
    # 1. Validate file path
    if not os.path.exists(video_path):
        print(f"Error: Video file not found at '{video_path}'")
        return

    # 2. Check for GPU availability and load the Faster Whisper model
    device = "cpu"
    compute_type = "int8"

    if torch.cuda.is_available():
        device = "cuda"
        compute_type = "float16"
        print("CUDA-enabled GPU detected! Using GPU for transcription.")
    else:
        print("No CUDA-enabled GPU found. Falling back to CPU.")

    print(f"Loading AI transcription model on {device.upper()}. This may take a moment...")
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure you have the required dependencies and drivers installed.")
        return

    # 3. Extract audio from video
    print("Extracting audio from video...")
    try:
        video_clip = VideoFileClip(video_path)
        audio_path = os.path.splitext(video_path)[0] + ".mp3"
        video_clip.audio.write_audiofile(audio_path)
    except Exception as e:
        print(f"Error extracting audio: {e}")
        return

    # 4. Transcribe the audio
    print("Transcribing audio to text. This might take a while for long videos.")
    print(f"Using model: {model_size} on {device.upper()}")
    if language:
        print(f"Language: {language} (forced)")
    else:
        print("Language: auto-detect")
    # Add VAD filter to speed up transcription by skipping silence
    segments, info = model.transcribe(audio_path, beam_size=5, vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500), language=language)

    # 5. Generate the SRT file
    srt_path = os.path.splitext(video_path)[0] + ".eng.srt"
    print(f"Processing transcription segments...")
    
    # Convert segments to list to get count
    segments_list = list(segments)
    print(f"Found {len(segments_list)} segments. Writing subtitles to {srt_path}")
    
    try:
        with open(srt_path, "w", encoding="utf-8") as srt_file:
            for i, segment in enumerate(segments_list):
                start_time = convert_seconds_to_srt_time_format(segment.start)
                end_time = convert_seconds_to_srt_time_format(segment.end)
                text = segment.text.strip()

                # Write the SRT entry
                srt_file.write(f"{i + 1}\n")
                srt_file.write(f"{start_time} --> {end_time}\n")
                srt_file.write(f"{text}\n\n")
                
                # Show progress every 100 segments
                if (i + 1) % 100 == 0:
                    print(f"  Processed {i + 1}/{len(segments_list)} segments...")

        print("SRT file created successfully!")

    except Exception as e:
        print(f"Error writing SRT file: {e}")
    finally:
        # Clean up the temporary audio file
        if os.path.exists(audio_path):
            os.remove(audio_path)
            print(f"Cleaned up temporary audio file: {audio_path}")

if __name__ == "__main__":
    # Check for the required command-line argument
    if len(sys.argv) < 2:
        print("Usage: python srt.py <path_to_video_file> [model_size] [language]")
        print("  model_size: tiny, base, small, medium, large (default: medium)")
        print("  language: en, fr, es, etc. (default: auto-detect)")
        print("Example: python srt.py video.mkv large en")
        sys.exit(1)

    video_file_path = sys.argv[1]
    model_size = sys.argv[2] if len(sys.argv) > 2 else "medium"
    language = sys.argv[3] if len(sys.argv) > 3 else None

    generate_srt_from_video(video_file_path, model_size, language)

