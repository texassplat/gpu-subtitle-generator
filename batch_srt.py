#!/usr/bin/env python3
"""
GPU-Accelerated Batch Subtitle Generator

This script processes entire directories of video files, generating .eng.srt subtitle 
files for each video using OpenAI's Whisper AI model with NVIDIA GPU acceleration.

Key Features:
- Batch processes entire directories of videos
- Automatically skips files that already have .eng.srt subtitles
- Processes videos one-by-one to avoid memory issues
- Provides detailed progress reporting and error handling
- Supports resume functionality (restart without losing progress)
- Automatic cleanup of temporary audio files

Usage:
    python batch_srt.py "/path/to/video/directory" [model_size]
    
Examples:
    python batch_srt.py "/media/tv/Season 1"
    python batch_srt.py "/media/movies" large
    
Supported Model Sizes:
    tiny, base, small, medium, large (default)
    
Requirements:
- NVIDIA GPU with CUDA support (recommended)
- Python 3.8+
- See requirements.txt for dependencies

Author: Created for efficient batch subtitle generation
License: MIT
"""

import sys
import os
import glob
import subprocess
import json
from pathlib import Path

# === CUDA SETUP ===
# Critical: cuDNN library path must be set BEFORE importing PyTorch/Whisper
# This ensures GPU acceleration works properly

import site
site_packages = site.getsitepackages()[0] if site.getsitepackages() else ""
if not site_packages:
    # Fallback for virtual environments
    import pathlib
    venv_path = pathlib.Path(sys.executable).parent.parent
    site_packages = str(venv_path / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")

cudnn_path = os.path.join(site_packages, "nvidia", "cudnn", "lib")
if os.path.exists(cudnn_path):
    # Add cuDNN library path to LD_LIBRARY_PATH
    current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if cudnn_path not in current_ld_path:
        os.environ["LD_LIBRARY_PATH"] = f"{cudnn_path}:{current_ld_path}" if current_ld_path else cudnn_path

# === IMPORTS ===
# Import AI and video processing libraries after CUDA setup
from moviepy import VideoFileClip
from faster_whisper import WhisperModel
import datetime
import torch

# === CONFIGURATION ===
# Supported video file extensions (case-insensitive)
VIDEO_EXTENSIONS = ['.mkv', '.mp4', '.avi', '.mov', '.wmv', '.flv', '.webm', '.m4v', '.mpg', '.mpeg']

def list_audio_tracks(video_path):
    """Lists all audio tracks in a video file with their metadata."""
    try:
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-print_format', 'json',
            '-show_streams',
            '-select_streams', 'a',
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        data = json.loads(result.stdout)

        tracks = []
        for i, stream in enumerate(data.get('streams', [])):
            track_info = {
                'index': i,
                'stream_index': stream.get('index', i),
                'language': stream.get('tags', {}).get('language', 'unknown'),
                'title': stream.get('tags', {}).get('title', ''),
                'codec': stream.get('codec_name', 'unknown')
            }
            tracks.append(track_info)

        return tracks
    except Exception as e:
        return []

def select_audio_track(video_path, audio_track=None, language=None):
    """Determines which audio track to use for extraction."""
    tracks = list_audio_tracks(video_path)

    if not tracks:
        return None

    # If specific track requested, use it
    if audio_track is not None:
        if 0 <= audio_track < len(tracks):
            return tracks[audio_track]['stream_index']
        else:
            return None

    # If language specified, try to find matching track
    if language:
        lang_lower = language.lower()
        for track in tracks:
            track_lang = track['language'].lower()
            if (track_lang == lang_lower or
                track_lang.startswith(lang_lower) or
                lang_lower.startswith(track_lang)):
                return track['stream_index']

    return None

def extract_audio_with_ffmpeg(video_path, audio_path, audio_stream_index=None):
    """Extracts audio from video using ffmpeg, optionally selecting a specific audio stream."""
    try:
        cmd = ['ffmpeg', '-y', '-i', video_path]

        if audio_stream_index is not None:
            cmd.extend(['-map', f'0:a:{audio_stream_index}'])

        cmd.extend(['-vn', '-acodec', 'libmp3lame', '-q:a', '2', audio_path])

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            return False

        return os.path.exists(audio_path)
    except Exception as e:
        return False

def convert_seconds_to_srt_time_format(seconds):
    """Converts a time in seconds to the SRT time format (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds_int = int(seconds % 60)
    milliseconds = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds_int:02d},{milliseconds:03d}"

def process_single_video(video_path, model, device, compute_type, language=None, audio_track=None):
    """Process a single video file to generate subtitles."""

    # Check if .eng.srt already exists
    srt_path = os.path.splitext(video_path)[0] + ".eng.srt"
    if os.path.exists(srt_path):
        print(f"  ✓ Skipping (subtitles exist): {os.path.basename(srt_path)}")
        return True

    print(f"\n  Processing: {os.path.basename(video_path)}")

    # 1. Select and extract audio from video
    audio_path = os.path.splitext(video_path)[0] + ".mp3"

    # Check if MP3 already exists (from previous interrupted run)
    if not os.path.exists(audio_path):
        print("    Extracting audio...")
        try:
            # Determine which audio track to use
            selected_stream = select_audio_track(video_path, audio_track, language)

            if selected_stream is not None:
                # Use ffmpeg for specific audio track selection
                success = extract_audio_with_ffmpeg(video_path, audio_path, selected_stream)
                if not success:
                    print(f"    ✗ Error extracting audio with ffmpeg")
                    return False
            else:
                # Use MoviePy for default audio track
                video_clip = VideoFileClip(video_path)
                video_clip.audio.write_audiofile(audio_path, logger=None)

            print("    ✓ Audio extracted")
        except Exception as e:
            print(f"    ✗ Error extracting audio: {e}")
            return False
    else:
        print(f"    ✓ Using existing audio: {os.path.basename(audio_path)}")

    # 2. Transcribe the audio
    print("    Transcribing audio...")
    try:
        segments, info = model.transcribe(
            audio_path,
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            language=language
        )
        
        # Convert segments to list
        segments_list = list(segments)
        print(f"    Found {len(segments_list)} segments")
        
        # 3. Write SRT file
        with open(srt_path, "w", encoding="utf-8") as srt_file:
            for i, segment in enumerate(segments_list):
                start_time = convert_seconds_to_srt_time_format(segment.start)
                end_time = convert_seconds_to_srt_time_format(segment.end)
                text = segment.text.strip()
                
                srt_file.write(f"{i + 1}\n")
                srt_file.write(f"{start_time} --> {end_time}\n")
                srt_file.write(f"{text}\n\n")
                
                # Show progress every 100 segments
                if (i + 1) % 100 == 0:
                    print(f"      Written {i + 1}/{len(segments_list)} segments...")
        
        print(f"    ✓ Subtitles saved: {os.path.basename(srt_path)}")
        
        # 4. Clean up MP3 file
        if os.path.exists(audio_path):
            os.remove(audio_path)
            print(f"    ✓ Cleaned up audio file")
        
        return True
        
    except Exception as e:
        print(f"    ✗ Error during transcription: {e}")
        return False

def process_directory(directory_path, model_size="large", language=None, audio_track=None):
    """Process all video files in a directory."""

    # Validate directory
    if not os.path.exists(directory_path):
        print(f"Error: Directory not found: {directory_path}")
        return

    if not os.path.isdir(directory_path):
        print(f"Error: Path is not a directory: {directory_path}")
        return
    
    # Find all video files
    video_files = []
    for ext in VIDEO_EXTENSIONS:
        video_files.extend(glob.glob(os.path.join(directory_path, f"*{ext}")))
        video_files.extend(glob.glob(os.path.join(directory_path, f"*{ext.upper()}")))
    
    # Sort files for consistent ordering
    video_files = sorted(set(video_files))
    
    if not video_files:
        print(f"No video files found in: {directory_path}")
        print(f"Looking for extensions: {', '.join(VIDEO_EXTENSIONS)}")
        return
    
    print(f"Found {len(video_files)} video files in: {directory_path}")
    
    # Check which files need processing
    files_to_process = []
    files_skipped = []
    
    for video_path in video_files:
        srt_path = os.path.splitext(video_path)[0] + ".eng.srt"
        if os.path.exists(srt_path):
            files_skipped.append(video_path)
        else:
            files_to_process.append(video_path)
    
    print(f"  • {len(files_to_process)} files need subtitles")
    print(f"  • {len(files_skipped)} files already have subtitles")
    
    if not files_to_process:
        print("\nAll files already have subtitles. Nothing to do!")
        return
    
    # Set up GPU/CPU
    device = "cpu"
    compute_type = "int8"
    
    if torch.cuda.is_available():
        device = "cuda"
        compute_type = "float16"
        print(f"\n✓ Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("\n✗ No GPU detected, using CPU (will be slower)")
    
    # Load model once for all files
    print(f"Loading Whisper model ({model_size})...")
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        print("✓ Model loaded successfully\n")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Process each video file
    print(f"Processing {len(files_to_process)} video files:")
    print("=" * 60)
    
    successful = 0
    failed = 0
    
    for i, video_path in enumerate(files_to_process, 1):
        print(f"\n[{i}/{len(files_to_process)}] {os.path.basename(video_path)}")

        if process_single_video(video_path, model, device, compute_type, language, audio_track):
            successful += 1
        else:
            failed += 1
    
    # Summary
    print("\n" + "=" * 60)
    print(f"✓ Processing complete!")
    print(f"  • Successful: {successful}")
    print(f"  • Failed: {failed}")
    print(f"  • Skipped (already had subtitles): {len(files_skipped)}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python batch_srt.py <directory_path> [model_size] [language] [audio_track]")
        print("\nModel sizes: tiny, base, small, medium, large (default)")
        print("Language: en, fr, es, etc. (default: auto-detect)")
        print("Audio track: 0, 1, 2... for specific track (default: auto-select based on language)")
        print("\nExamples:")
        print('  python batch_srt.py "/mnt/z/TV Shows/Call the Midwife/Season 3"')
        print('  python batch_srt.py "/mnt/z/TV Shows/Call the Midwife/Season 3" large')
        print('  python batch_srt.py "/mnt/z/TV Shows/Call the Midwife/Season 3" large en')
        print('  python batch_srt.py "/mnt/z/TV Shows/Call the Midwife/Season 3" large en 1')
        sys.exit(1)

    directory_path = sys.argv[1]
    model_size = sys.argv[2] if len(sys.argv) > 2 else "large"
    language = sys.argv[3] if len(sys.argv) > 3 else None
    audio_track = int(sys.argv[4]) if len(sys.argv) > 4 else None

    print(f"Batch Subtitle Generator")
    print(f"Directory: {directory_path}")
    print(f"Model: {model_size}")
    if language:
        print(f"Language: {language} (forced)")
    else:
        print(f"Language: auto-detect")
    if audio_track is not None:
        print(f"Audio track: {audio_track} (forced)")
    else:
        print(f"Audio track: auto-select")
    print("-" * 60)

    process_directory(directory_path, model_size, language, audio_track)