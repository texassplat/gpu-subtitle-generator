#!/usr/bin/env python3
import sys
import os

def transcribe_mp3(audio_path, model_size="medium"):
    """Transcribe an MP3 file directly"""
    
    # Import after setting paths
    from faster_whisper import WhisperModel
    import torch
    
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    print(f"Using {device.upper()} with model: {model_size}")
    
    # Load model
    print("Loading Whisper model...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    
    # Transcribe
    print("Starting transcription...")
    segments, info = model.transcribe(audio_path, beam_size=5, vad_filter=True, 
                                     vad_parameters=dict(min_silence_duration_ms=500))
    
    # Convert to list and save SRT
    segments_list = list(segments)
    print(f"Found {len(segments_list)} segments")
    
    # Generate SRT file
    srt_path = os.path.splitext(audio_path)[0] + ".eng.srt"
    
    def format_time(seconds):
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, segment in enumerate(segments_list):
            f.write(f"{i + 1}\n")
            f.write(f"{format_time(segment.start)} --> {format_time(segment.end)}\n")
            f.write(f"{segment.text.strip()}\n\n")
            
            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{len(segments_list)} segments...")
    
    print(f"✓ SRT file saved to: {srt_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python transcribe_audio.py <audio.mp3>")
        sys.exit(1)
    
    transcribe_mp3(sys.argv[1])