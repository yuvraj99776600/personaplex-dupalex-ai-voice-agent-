"""
Quick test for PersonaPlex Modal endpoint
Run: python quick_test.py
"""

import requests
import base64
import struct
import os

# Your Modal endpoint
ENDPOINT = "https://mltlmaindev--personaplex-mltl-inference-endpoint.modal.run"

def create_test_wav(duration=3.0, sample_rate=24000):
    """Create a simple test WAV with a tone (more realistic than noise)"""
    import math
    
    samples = int(sample_rate * duration)
    
    # Generate a simple 440Hz tone (A note) - simulates someone saying "ahhh"
    audio_data = []
    for i in range(samples):
        # Sine wave at 440Hz with fade in/out
        t = i / sample_rate
        envelope = min(t * 4, 1.0, (duration - t) * 4)  # Fade in/out
        sample = int(32767 * 0.3 * envelope * math.sin(2 * math.pi * 440 * t))
        audio_data.append(max(-32768, min(32767, sample)))
    
    # Create WAV header
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    data_size = len(audio_data) * block_align
    
    header = struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF',
        36 + data_size,
        b'WAVE',
        b'fmt ',
        16,
        1,  # PCM
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b'data',
        data_size
    )
    
    audio_bytes = struct.pack(f'<{len(audio_data)}h', *audio_data)
    return header + audio_bytes


def test_endpoint():
    print("=" * 50)
    print("PersonaPlex Modal Endpoint Test")
    print("=" * 50)
    
    # Check if there's a real audio file to use
    test_files = ["test.wav", "input.wav", "sample.wav"]
    audio_bytes = None
    
    for f in test_files:
        if os.path.exists(f):
            print(f"Found audio file: {f}")
            with open(f, "rb") as file:
                audio_bytes = file.read()
            break
    
    if audio_bytes is None:
        print("No audio file found, creating test tone...")
        audio_bytes = create_test_wav(duration=3.0)
        # Save it for reference
        with open("test_tone.wav", "wb") as f:
            f.write(audio_bytes)
        print("Created test_tone.wav (3 second 440Hz tone)")
    
    print(f"\nInput audio: {len(audio_bytes)} bytes")
    
    # Encode to base64
    audio_b64 = base64.b64encode(audio_bytes).decode()
    
    # Prepare request
    payload = {
        "audio_base64": audio_b64,
        "text_prompt": "You are a helpful AI assistant. Respond briefly and clearly.",
        "voice_prompt": "NATF0.pt"  # Natural Female voice
    }
    
    print(f"\nSending to: {ENDPOINT}")
    print("Text prompt:", payload["text_prompt"][:50] + "...")
    print("Voice: NATF0.pt (Natural Female)")
    print("\nWaiting for response (this may take 30-60 seconds on cold start)...")
    
    try:
        response = requests.post(
            ENDPOINT,
            json=payload,
            timeout=180  # 3 minute timeout
        )
        
        if response.status_code != 200:
            print(f"\nError: {response.status_code}")
            print(response.text[:500])
            return
        
        result = response.json()
        
        if "error" in result:
            print(f"\nAPI Error: {result['error']}")
            return
        
        # Decode and save output
        output_audio = base64.b64decode(result["audio_base64"])
        output_file = "output_response.wav"
        with open(output_file, "wb") as f:
            f.write(output_audio)
        
        print("\n" + "=" * 50)
        print("SUCCESS!")
        print("=" * 50)
        print(f"\nOutput saved: {output_file} ({len(output_audio)} bytes)")
        print(f"Sample rate: {result.get('sample_rate', 24000)} Hz")
        print(f"\nTranscript: {result['transcript']}")
        print("\nPlay the output with: ")
        print(f"  - Windows: start {output_file}")
        print(f"  - Mac: afplay {output_file}")
        print(f"  - Linux: aplay {output_file}")
        
    except requests.exceptions.Timeout:
        print("\nTimeout! The endpoint might be cold starting. Try again in a minute.")
    except Exception as e:
        print(f"\nError: {e}")


if __name__ == "__main__":
    test_endpoint()
