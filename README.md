# PersonaPlex on Modal - MLTL Experimental Deployment

Deploy NVIDIA PersonaPlex (7B full-duplex speech-to-speech model) on Modal for testing.

## Quick Start

### 1. Install Dependencies

```powershell
# Install Modal CLI
pip install modal

# Authenticate with Modal
modal setup
```

### 2. Set Up Secrets

```powershell
# Create HuggingFace secret (required for model download)
modal secret create huggingface HF_TOKEN=hf_your_token_here
```

Get your HuggingFace token from: https://huggingface.co/settings/tokens

### 3. Deploy

```powershell
cd personaplex-modal

# Deploy to Modal (first deploy downloads ~15GB models, takes 5-10 mins)
modal deploy modal_personaplex.py
```

### 4. Test

```powershell
# Quick test (creates synthetic audio and runs inference)
modal run modal_personaplex.py::test_offline_inference

# Or use the test client
pip install numpy requests
python test_personaplex.py --test-health
python test_personaplex.py --test-voices
python test_personaplex.py --test-inference --input your_audio.wav
```

## Files

| File | Purpose |
|------|---------|
| `modal_personaplex.py` | Main Modal deployment script |
| `test_personaplex.py` | Test client for inference |
| `README.md` | This documentation |

## Usage

### Offline Inference (Turn-based)

Best for testing. Submit audio, get response audio back.

```python
from modal_personaplex import PersonaPlexModel

model = PersonaPlexModel()

# Load your WAV file (24kHz mono)
with open("input.wav", "rb") as f:
    audio_bytes = f.read()

result = model.run_offline_inference.remote(
    input_audio_bytes=audio_bytes,
    text_prompt="You are a helpful assistant.",
    voice_prompt="NATF0.pt",  # Natural Female voice 0
)

# Save output
with open("output.wav", "wb") as f:
    f.write(result["audio_bytes"])

print(f"AI said: {result['transcript']}")
```

### HTTP Endpoint

After deploying, you get a URL like:
`https://your-account--personaplex-mltl-inference-endpoint.modal.run`

```python
import requests
import base64

# Encode audio
with open("input.wav", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

# Call API
response = requests.post(
    "https://your-endpoint.modal.run",
    json={
        "audio_base64": audio_b64,
        "text_prompt": "You are a helpful assistant.",
        "voice_prompt": "NATF0.pt",
    }
)

result = response.json()
output_audio = base64.b64decode(result["audio_base64"])
print(f"Transcript: {result['transcript']}")
```

## Voice Prompts

PersonaPlex includes pre-trained voice embeddings:

| Voice | Description |
|-------|-------------|
| `NATF0.pt` - `NATF3.pt` | Natural Female voices (4 variants) |
| `NATM0.pt` - `NATM3.pt` | Natural Male voices (4 variants) |
| `VARF0.pt` - `VARF4.pt` | Variable Female voices (5 variants) |
| `VARM0.pt` - `VARM4.pt` | Variable Male voices (5 variants) |

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `text_prompt` | Required | System prompt wrapped in `<system>` tags |
| `voice_prompt` | `NATF0.pt` | Voice embedding file |
| `temp_audio` | 0.8 | Audio sampling temperature (higher = more varied) |
| `temp_text` | 0.7 | Text sampling temperature |
| `topk_audio` | 250 | Top-k for audio token sampling |
| `topk_text` | 25 | Top-k for text token sampling |
| `seed` | 42424242 | Random seed (0 for random) |

## Audio Format Requirements

PersonaPlex expects:
- **Format**: WAV (PCM)
- **Sample Rate**: 24,000 Hz
- **Channels**: Mono (1 channel)
- **Bit Depth**: 16-bit

Convert with ffmpeg:
```bash
ffmpeg -i input.mp3 -ar 24000 -ac 1 -acodec pcm_s16le output.wav
```

## GPU Configuration

Default: A100-40GB (~$2.06/hr on Modal)

Edit `modal_personaplex.py` to change:

```python
# Production (recommended)
GPU_CONFIG = modal.gpu.A100(count=1, size="40GB")

# Budget testing (may work, untested)
GPU_CONFIG = modal.gpu.A10G(count=1)  # 24GB, ~$1.10/hr

# Minimum viable (experimental)
GPU_CONFIG = modal.gpu.T4(count=1)  # 16GB, ~$0.59/hr
```

## Cost Estimation

| Usage | GPU | Cost |
|-------|-----|------|
| Model load (cold start) | A100-40GB | ~$0.50 (15 min) |
| Inference (3s audio) | A100-40GB | ~$0.03 (1 min) |
| Warm container (idle) | A100-40GB | ~$0.17/5min |

**Tip**: Use the volume cache (`personaplex-model-cache`) to skip model downloads after first run.

## Integration with MLTL

For real-time streaming (future):
1. PersonaPlex server runs on Modal with WebSocket
2. MLTL frontend connects via WebSocket
3. Audio chunks streamed bidirectionally

Currently only offline inference is implemented. WebSocket streaming is TODO.

## Troubleshooting

### "CUDA out of memory"
- Switch to larger GPU: `modal.gpu.A100(size="80GB")`
- Or reduce batch size in inference

### "Model download failed"
- Check HF_TOKEN secret: `modal secret list`
- Verify token has read access to `nvidia/personaplex-7b-v1`

### "WAV file format error"
- Convert to 24kHz mono: `ffmpeg -i input.mp3 -ar 24000 -ac 1 output.wav`

### Slow cold starts
- First run downloads ~15GB of models
- Subsequent runs use cached volume
- Use `container_idle_timeout=300` to keep warm

## Links

- [NVIDIA PersonaPlex GitHub](https://github.com/NVIDIA/personaplex)
- [PersonaPlex HuggingFace](https://huggingface.co/nvidia/personaplex-7b-v1)
- [Modal Documentation](https://modal.com/docs)
- [Modal GPU Pricing](https://modal.com/pricing)
