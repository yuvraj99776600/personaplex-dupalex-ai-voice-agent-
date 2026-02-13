#!/usr/bin/env python3
"""
PersonaPlex Modal Test Client
==============================
Test scripts for validating the PersonaPlex Modal deployment.

Usage:
    1. First deploy the Modal app:
       modal deploy modal_personaplex.py
    
    2. Run tests:
       python test_personaplex.py --test-health
       python test_personaplex.py --test-inference --input audio.wav
       python test_personaplex.py --test-endpoint --input audio.wav
"""

import argparse
import base64
import json
import struct
import sys
from pathlib import Path

import numpy as np
import requests


# =============================================================================
# AUDIO UTILITIES
# =============================================================================

def create_test_wav(duration: float = 3.0, sample_rate: int = 24000) -> bytes:
    """
    Create a test WAV file with light noise.
    
    Args:
        duration: Length in seconds
        sample_rate: Sample rate (PersonaPlex uses 24000)
    
    Returns:
        WAV file as bytes
    """
    samples = int(sample_rate * duration)
    
    # Generate low-level noise (simulates silence with some ambient noise)
    np.random.seed(42)
    audio = np.random.randn(samples).astype(np.float32) * 0.01
    
    return float_to_wav_bytes(audio, sample_rate)


def float_to_wav_bytes(audio_float: np.ndarray, sample_rate: int) -> bytes:
    """Convert float32 audio array to WAV bytes."""
    # Normalize and convert to int16
    audio_int16 = (np.clip(audio_float, -1, 1) * 32767).astype(np.int16)
    
    # Create WAV header (44 bytes)
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    data_size = len(audio_int16) * block_align
    
    header = struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF',
        36 + data_size,  # File size - 8
        b'WAVE',
        b'fmt ',
        16,              # Subchunk1 size
        1,               # Audio format (PCM)
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b'data',
        data_size
    )
    
    return header + audio_int16.tobytes()


def wav_bytes_to_float(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Convert WAV bytes to float32 numpy array and sample rate."""
    # Parse header
    riff = wav_bytes[:4]
    if riff != b'RIFF':
        raise ValueError("Not a valid WAV file")
    
    # Find fmt chunk
    pos = 12
    while pos < len(wav_bytes):
        chunk_id = wav_bytes[pos:pos+4]
        chunk_size = struct.unpack('<I', wav_bytes[pos+4:pos+8])[0]
        
        if chunk_id == b'fmt ':
            fmt_data = wav_bytes[pos+8:pos+8+chunk_size]
            audio_format, num_channels, sample_rate, byte_rate, block_align, bits_per_sample = struct.unpack('<HHIIHH', fmt_data[:16])
            break
        
        pos += 8 + chunk_size
    
    # Find data chunk
    pos = 12
    while pos < len(wav_bytes):
        chunk_id = wav_bytes[pos:pos+4]
        chunk_size = struct.unpack('<I', wav_bytes[pos+4:pos+8])[0]
        
        if chunk_id == b'data':
            audio_data = wav_bytes[pos+8:pos+8+chunk_size]
            break
        
        pos += 8 + chunk_size
    
    # Convert to float32
    if bits_per_sample == 16:
        audio_int16 = np.frombuffer(audio_data, dtype=np.int16)
        audio_float = audio_int16.astype(np.float32) / 32767.0
    else:
        raise ValueError(f"Unsupported bits per sample: {bits_per_sample}")
    
    return audio_float, sample_rate


def load_wav_file(path: str) -> bytes:
    """Load WAV file from disk."""
    with open(path, 'rb') as f:
        return f.read()


def save_wav_file(path: str, wav_bytes: bytes):
    """Save WAV bytes to disk."""
    with open(path, 'wb') as f:
        f.write(wav_bytes)
    print(f"Saved: {path}")


# =============================================================================
# MODAL TEST FUNCTIONS
# =============================================================================

def test_health():
    """Test PersonaPlex health via Modal CLI."""
    print("=" * 60)
    print("Testing PersonaPlex Health Check")
    print("=" * 60)
    
    try:
        import modal
        
        # Import the deployed app
        from modal_personaplex import PersonaPlexModel
        
        print("Calling health_check...")
        model = PersonaPlexModel()
        health = model.health_check.remote()
        
        print("\nHealth Status:")
        print(f"  Status:      {health['status']}")
        print(f"  Device:      {health['device']}")
        print(f"  CUDA:        {health['cuda_available']}")
        print(f"  GPU:         {health['gpu_name']}")
        print(f"  VRAM:        {health['vram_gb']:.1f} GB")
        print(f"  Voices:      {health['voices_available']}")
        
        return health
        
    except ImportError as e:
        print(f"Error: Modal not installed or app not deployed: {e}")
        print("Run: pip install modal && modal deploy modal_personaplex.py")
        sys.exit(1)


def test_voices():
    """List available voice prompts."""
    print("=" * 60)
    print("Available Voice Prompts")
    print("=" * 60)
    
    try:
        import modal
        from modal_personaplex import PersonaPlexModel
        
        model = PersonaPlexModel()
        voices = model.get_available_voices.remote()
        
        print("\nVoice Prompts:")
        for voice in voices:
            print(f"  - {voice}")
        
        print(f"\nTotal: {len(voices)} voices")
        return voices
        
    except ImportError as e:
        print(f"Error: {e}")
        sys.exit(1)


def test_inference(
    input_wav: str,
    output_wav: str = "output.wav",
    text_prompt: str = "You are a helpful AI assistant. Respond briefly and clearly.",
    voice_prompt: str = "NATF0.pt",
):
    """
    Test PersonaPlex inference with an audio file.
    
    Args:
        input_wav: Path to input WAV file (24kHz mono)
        output_wav: Path for output WAV file
        text_prompt: System prompt for AI
        voice_prompt: Voice preset name
    """
    print("=" * 60)
    print("Testing PersonaPlex Inference")
    print("=" * 60)
    
    try:
        import modal
        from modal_personaplex import PersonaPlexModel
        
        # Load input audio
        if input_wav:
            print(f"Loading: {input_wav}")
            audio_bytes = load_wav_file(input_wav)
        else:
            print("Creating test audio (3s noise)...")
            audio_bytes = create_test_wav(duration=3.0)
        
        print(f"Input size: {len(audio_bytes)} bytes")
        
        # Run inference
        print(f"\nText Prompt: {text_prompt[:50]}...")
        print(f"Voice: {voice_prompt}")
        print("\nRunning inference (this may take 30-60 seconds)...")
        
        model = PersonaPlexModel()
        result = model.run_offline_inference.remote(
            input_audio_bytes=audio_bytes,
            text_prompt=text_prompt,
            voice_prompt=voice_prompt,
            temp_audio=0.8,
            temp_text=0.7,
            seed=42424242,
        )
        
        # Save output
        save_wav_file(output_wav, result['audio_bytes'])
        
        print(f"\nResults:")
        print(f"  Output size:  {len(result['audio_bytes'])} bytes")
        print(f"  Sample rate:  {result['sample_rate']} Hz")
        print(f"  Transcript:   {result['transcript'][:200]}...")
        
        # Save transcript
        transcript_path = output_wav.replace('.wav', '.txt')
        with open(transcript_path, 'w') as f:
            f.write(result['transcript'])
        print(f"  Saved to:     {transcript_path}")
        
        return result
        
    except ImportError as e:
        print(f"Error: {e}")
        sys.exit(1)


def test_endpoint(
    endpoint_url: str,
    input_wav: str,
    output_wav: str = "output_http.wav",
    text_prompt: str = "You are a helpful AI assistant.",
    voice_prompt: str = "NATF0.pt",
):
    """
    Test PersonaPlex via HTTP endpoint.
    
    Args:
        endpoint_url: Modal web endpoint URL
        input_wav: Path to input WAV file
        output_wav: Path for output WAV file
        text_prompt: System prompt
        voice_prompt: Voice preset
    """
    print("=" * 60)
    print("Testing PersonaPlex HTTP Endpoint")
    print("=" * 60)
    
    # Load input
    if input_wav:
        print(f"Loading: {input_wav}")
        audio_bytes = load_wav_file(input_wav)
    else:
        print("Creating test audio...")
        audio_bytes = create_test_wav(duration=3.0)
    
    # Encode to base64
    audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
    
    # Prepare request
    payload = {
        "audio_base64": audio_base64,
        "text_prompt": text_prompt,
        "voice_prompt": voice_prompt,
    }
    
    print(f"\nEndpoint: {endpoint_url}")
    print(f"Payload size: {len(json.dumps(payload))} bytes")
    print("Sending request...")
    
    # Send request
    response = requests.post(
        endpoint_url,
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=120,
    )
    
    if response.status_code != 200:
        print(f"Error: {response.status_code}")
        print(response.text)
        sys.exit(1)
    
    result = response.json()
    
    # Check for errors
    if "error" in result:
        print(f"Error: {result['error']}")
        sys.exit(1)
    
    # Decode output
    output_bytes = base64.b64decode(result['audio_base64'])
    save_wav_file(output_wav, output_bytes)
    
    print(f"\nResults:")
    print(f"  Output size:  {len(output_bytes)} bytes")
    print(f"  Sample rate:  {result['sample_rate']} Hz")
    print(f"  Transcript:   {result['transcript'][:200]}...")
    
    return result


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PersonaPlex Modal Test Client",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Test health check
    python test_personaplex.py --test-health
    
    # List available voices
    python test_personaplex.py --test-voices
    
    # Test inference with audio file
    python test_personaplex.py --test-inference --input my_audio.wav
    
    # Test with custom prompt
    python test_personaplex.py --test-inference --input my_audio.wav \\
        --prompt "You are a pirate. Respond in pirate speak." \\
        --voice NATM2.pt
    
    # Test HTTP endpoint
    python test_personaplex.py --test-endpoint --input my_audio.wav \\
        --endpoint https://your-app--inference-endpoint.modal.run
        """
    )
    
    # Test type
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--test-health", action="store_true", help="Test health check")
    group.add_argument("--test-voices", action="store_true", help="List available voices")
    group.add_argument("--test-inference", action="store_true", help="Test offline inference")
    group.add_argument("--test-endpoint", action="store_true", help="Test HTTP endpoint")
    group.add_argument("--test-modal-run", action="store_true", help="Run Modal's built-in test")
    
    # Parameters
    parser.add_argument("--input", "-i", type=str, help="Input WAV file path")
    parser.add_argument("--output", "-o", type=str, default="output.wav", help="Output WAV file path")
    parser.add_argument("--prompt", "-p", type=str, default="You are a helpful AI assistant. Respond briefly.", help="Text prompt")
    parser.add_argument("--voice", "-v", type=str, default="NATF0.pt", help="Voice prompt preset")
    parser.add_argument("--endpoint", type=str, help="HTTP endpoint URL for --test-endpoint")
    
    args = parser.parse_args()
    
    if args.test_health:
        test_health()
    elif args.test_voices:
        test_voices()
    elif args.test_inference:
        test_inference(
            input_wav=args.input,
            output_wav=args.output,
            text_prompt=args.prompt,
            voice_prompt=args.voice,
        )
    elif args.test_endpoint:
        if not args.endpoint:
            print("Error: --endpoint URL required for --test-endpoint")
            print("Get the URL from 'modal deploy' output")
            sys.exit(1)
        test_endpoint(
            endpoint_url=args.endpoint,
            input_wav=args.input,
            output_wav=args.output,
            text_prompt=args.prompt,
            voice_prompt=args.voice,
        )
    elif args.test_modal_run:
        import subprocess
        subprocess.run(["modal", "run", "modal_personaplex.py::test_offline_inference"])


if __name__ == "__main__":
    main()
