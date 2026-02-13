# =============================================================================
# PersonaPlex on Modal - NVIDIA Full-Duplex Speech-to-Speech Model
# =============================================================================
#
# This Modal app deploys PersonaPlex for experimental testing.
# PersonaPlex is a 7B parameter Moshi-based model for real-time voice conversations.
#
# Usage:
#   1. Install modal: pip install modal
#   2. Authenticate: modal setup
#   3. Set HuggingFace token: modal secret create huggingface HF_TOKEN=your_token
#   4. Deploy: modal deploy modal_personaplex.py
#   5. Test: modal run modal_personaplex.py::test_offline_inference
#
# =============================================================================

import modal
import os
from pathlib import Path

# =============================================================================
# MODAL APP CONFIGURATION
# =============================================================================

app = modal.App("personaplex-mltl")

# Docker image with all dependencies
personaplex_image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/cuda:12.4.1-devel-ubuntu22.04",
        add_python="3.12"
    )
    .apt_install(
        "git",
        "ffmpeg",
        "libsndfile1",
        "openssl",
    )
    .pip_install(
        "torch>=2.2.0",
        "torchaudio>=2.2.0",
        "numpy",
        "sentencepiece",
        "huggingface_hub",
        "safetensors",
        "aiohttp",
        "einops",
        "sphn",  # Audio processing library used by PersonaPlex
        "fastapi",  # Required for web endpoints
    )
    # Clone PersonaPlex repo and install moshi package
    .run_commands(
        "git clone https://github.com/NVIDIA/personaplex.git /personaplex",
        "pip install /personaplex/moshi/."
    )
)

# Volume for caching model weights (saves download time on subsequent runs)
model_cache = modal.Volume.from_name("personaplex-model-cache", create_if_missing=True)
MODEL_CACHE_PATH = "/model_cache"

# =============================================================================
# GPU CONFIGURATION
# =============================================================================
# PersonaPlex requires ~15GB VRAM for inference
# A100-40GB or A100-80GB recommended for production
# T4 or L4 may work for testing but will be slower

GPU_CONFIG = "A100-40GB"  # Production
# GPU_CONFIG = "A10G"  # Budget testing (24GB, may be tight)
# GPU_CONFIG = "T4"    # Minimum viable (16GB, experimental)

# =============================================================================
# PERSONAPLEX MODEL CLASS
# =============================================================================

@app.cls(
    image=personaplex_image,
    gpu=GPU_CONFIG,
    volumes={MODEL_CACHE_PATH: model_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=600,  # 10 minute timeout for long conversations
    scaledown_window=300,  # Keep warm for 5 minutes
)
class PersonaPlexModel:
    """PersonaPlex inference wrapper for Modal deployment."""
    
    @modal.enter()
    def load_model(self):
        """Load model weights on container startup."""
        import torch
        from huggingface_hub import hf_hub_download
        from moshi.models import loaders
        
        # Set HuggingFace token from secret
        os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hf_repo = "nvidia/personaplex-7b-v1"
        
        print(f"[PersonaPlex] Loading model on {self.device}...")
        print(f"[PersonaPlex] CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"[PersonaPlex] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[PersonaPlex] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # Download model files (cached in volume)
        cache_dir = Path(MODEL_CACHE_PATH) / "models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        print("[PersonaPlex] Downloading Mimi (audio codec)...")
        mimi_weight = hf_hub_download(
            self.hf_repo, 
            loaders.MIMI_NAME,
            cache_dir=str(cache_dir)
        )
        
        print("[PersonaPlex] Downloading Moshi LM...")
        moshi_weight = hf_hub_download(
            self.hf_repo,
            loaders.MOSHI_NAME,
            cache_dir=str(cache_dir)
        )
        
        print("[PersonaPlex] Downloading tokenizer...")
        tokenizer_path = hf_hub_download(
            self.hf_repo,
            loaders.TEXT_TOKENIZER_NAME,
            cache_dir=str(cache_dir)
        )
        
        print("[PersonaPlex] Downloading voice prompts...")
        voices_tgz = hf_hub_download(
            self.hf_repo,
            "voices.tgz",
            cache_dir=str(cache_dir)
        )
        
        # Extract voice prompts
        import tarfile
        voices_dir = Path(cache_dir) / "voices"
        if not voices_dir.exists():
            print("[PersonaPlex] Extracting voice prompts...")
            with tarfile.open(voices_tgz, "r:gz") as tar:
                tar.extractall(path=cache_dir)
        
        self.voice_prompt_dir = str(voices_dir)
        
        # Load Mimi (audio encoder/decoder)
        print("[PersonaPlex] Loading Mimi codec...")
        self.mimi = loaders.get_mimi(mimi_weight, self.device)
        self.other_mimi = loaders.get_mimi(mimi_weight, self.device)
        print("[PersonaPlex] Mimi loaded!")
        
        # Load tokenizer
        import sentencepiece
        self.text_tokenizer = sentencepiece.SentencePieceProcessor(tokenizer_path)
        
        # Load Moshi LM
        print("[PersonaPlex] Loading Moshi LM (7B parameters)...")
        self.lm = loaders.get_moshi_lm(moshi_weight, device=self.device)
        self.lm.eval()
        print("[PersonaPlex] Moshi LM loaded!")
        
        # Save paths for later
        self.mimi_weight = mimi_weight
        self.moshi_weight = moshi_weight
        self.tokenizer_path = tokenizer_path
        
        # Commit volume to persist cache
        model_cache.commit()
        
        print("[PersonaPlex] Model initialization complete!")
    
    def _wrap_with_system_tags(self, text: str) -> str:
        """Add system tags as the model expects."""
        cleaned = text.strip()
        if cleaned.startswith("<system>") and cleaned.endswith("<system>"):
            return cleaned
        return f"<system> {cleaned} <system>"
    
    @modal.method()
    def run_offline_inference(
        self,
        input_audio_bytes: bytes,
        text_prompt: str = "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way.",
        voice_prompt: str = "NATF0.pt",
        temp_audio: float = 0.8,
        temp_text: float = 0.7,
        topk_audio: int = 250,
        topk_text: int = 25,
        seed: int = 42424242,
    ) -> dict:
        """
        Run offline inference on audio input.
        
        Args:
            input_audio_bytes: Raw WAV file bytes (24kHz mono)
            text_prompt: System prompt for the AI persona
            voice_prompt: Voice preset filename (NATF0.pt, NATM1.pt, etc.)
            temp_audio: Audio sampling temperature
            temp_text: Text sampling temperature
            topk_audio: Top-k for audio sampling
            topk_text: Top-k for text sampling
            seed: Random seed for reproducibility
            
        Returns:
            dict with 'audio_bytes' (WAV), 'text_tokens' (list), 'transcript' (str)
        """
        import torch
        import numpy as np
        import tempfile
        import json
        from pathlib import Path
        from moshi.models import LMGen
        from moshi.models.lm import load_audio as lm_load_audio, _iterate_audio as lm_iterate_audio, encode_from_sphn as lm_encode_from_sphn
        import sphn
        
        # Seed for reproducibility
        if seed > 0:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            import random
            random.seed(seed)
            np.random.seed(seed)
        
        # Write input audio to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(input_audio_bytes)
            input_wav = f.name
        
        try:
            # Setup voice prompt path
            voice_prompt_path = os.path.join(self.voice_prompt_dir, voice_prompt)
            if not os.path.exists(voice_prompt_path):
                raise FileNotFoundError(f"Voice prompt not found: {voice_prompt}")
            
            # Create LMGen for inference
            frame_size = int(self.mimi.sample_rate / self.mimi.frame_rate)
            lm_gen = LMGen(
                self.lm,
                audio_silence_frame_cnt=int(0.5 * self.mimi.frame_rate),
                sample_rate=self.mimi.sample_rate,
                device=str(self.device),
                frame_rate=self.mimi.frame_rate,
                save_voice_prompt_embeddings=False,
                use_sampling=True,
                temp=temp_audio,
                temp_text=temp_text,
                top_k=topk_audio,
                top_k_text=topk_text,
            )
            
            # Enable streaming mode
            self.mimi.streaming_forever(1)
            self.other_mimi.streaming_forever(1)
            lm_gen.streaming_forever(1)
            
            # Warmup
            with torch.no_grad():
                self._warmup(lm_gen, frame_size)
            
            # Load voice prompt
            if voice_prompt_path.endswith('.pt'):
                lm_gen.load_voice_prompt_embeddings(voice_prompt_path)
            else:
                lm_gen.load_voice_prompt(voice_prompt_path)
            
            # Load text prompt
            wrapped_prompt = self._wrap_with_system_tags(text_prompt)
            lm_gen.text_prompt_tokens = self.text_tokenizer.encode(wrapped_prompt)
            
            # Reset streaming and run prompts
            self.mimi.reset_streaming()
            self.other_mimi.reset_streaming()
            lm_gen.reset_streaming()
            lm_gen.step_system_prompts(self.mimi)
            self.mimi.reset_streaming()
            
            # Load user audio
            sample_rate = self.mimi.sample_rate
            user_audio = lm_load_audio(input_wav, sample_rate)
            total_target_samples = user_audio.shape[-1]
            
            # Run inference
            generated_frames = []
            generated_text_tokens = []
            
            with torch.no_grad():
                for user_encoded in lm_encode_from_sphn(
                    self.mimi,
                    lm_iterate_audio(user_audio, sample_interval_size=lm_gen._frame_size, pad=True),
                    max_batch=1,
                ):
                    steps = user_encoded.shape[-1]
                    for c in range(steps):
                        step_in = user_encoded[:, :, c:c+1]
                        tokens = lm_gen.step(step_in)
                        if tokens is None:
                            continue
                        
                        # Decode audio
                        pcm = self.mimi.decode(tokens[:, 1:9])
                        _ = self.other_mimi.decode(tokens[:, 1:9])
                        pcm = pcm.detach().cpu().numpy()[0, 0]
                        generated_frames.append(pcm)
                        
                        # Decode text
                        text_token = tokens[0, 0, 0].item()
                        if text_token not in (0, 3):
                            _text = self.text_tokenizer.id_to_piece(text_token)
                            _text = _text.replace("▁", " ")
                            generated_text_tokens.append(_text)
            
            if len(generated_frames) == 0:
                raise RuntimeError("No audio frames generated")
            
            # Concatenate and trim output
            output_pcm = np.concatenate(generated_frames, axis=-1)
            if output_pcm.shape[-1] > total_target_samples:
                output_pcm = output_pcm[:total_target_samples]
            elif output_pcm.shape[-1] < total_target_samples:
                pad_len = total_target_samples - output_pcm.shape[-1]
                output_pcm = np.concatenate([output_pcm, np.zeros(pad_len, dtype=output_pcm.dtype)], axis=-1)
            
            # Write output WAV
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                output_wav = f.name
            sphn.write_wav(output_wav, output_pcm, sample_rate)
            
            with open(output_wav, "rb") as f:
                output_audio_bytes = f.read()
            
            # Cleanup
            os.unlink(output_wav)
            
            transcript = "".join(generated_text_tokens).strip()
            
            return {
                "audio_bytes": output_audio_bytes,
                "text_tokens": generated_text_tokens,
                "transcript": transcript,
                "sample_rate": sample_rate,
            }
            
        finally:
            os.unlink(input_wav)
    
    def _warmup(self, lm_gen, frame_size):
        """Warmup model for CUDA graphs - called AFTER streaming_forever()."""
        import torch
        
        # Shape must be [Batch, Channels, Time] for Mimi encoder
        # Run warmup like the official offline.py does
        for _ in range(4):
            chunk = torch.zeros(1, 1, frame_size, dtype=torch.float32, device=self.device)
            codes = self.mimi.encode(chunk)
            _ = self.other_mimi.encode(chunk)
            for c in range(codes.shape[-1]):
                tokens = lm_gen.step(codes[:, :, c:c+1])
                if tokens is None:
                    continue
                # Decode agent audio channels to ensure decode graphs/states are primed
                _ = self.mimi.decode(tokens[:, 1:9])
                _ = self.other_mimi.decode(tokens[:, 1:9])
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    
    @modal.method()
    def get_available_voices(self) -> list:
        """Return list of available voice prompts."""
        voices = []
        for f in os.listdir(self.voice_prompt_dir):
            if f.endswith('.pt'):
                voices.append(f)
        return sorted(voices)
    
    @modal.method()
    def health_check(self) -> dict:
        """Check if model is loaded and ready."""
        import torch
        return {
            "status": "healthy",
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0,
            "voices_available": len(self.get_available_voices.local()),
        }


# =============================================================================
# STANDALONE FUNCTIONS FOR TESTING
# =============================================================================

@app.function(
    image=personaplex_image,
    gpu=GPU_CONFIG,
    volumes={MODEL_CACHE_PATH: model_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=300,
)
def test_offline_inference():
    """
    Test function to verify PersonaPlex is working.
    Creates a simple test audio and runs inference.
    """
    import numpy as np
    import io
    import struct
    
    print("[Test] Starting PersonaPlex test...")
    
    # Create test audio: 3 seconds of silence + light noise (simulating user input)
    sample_rate = 24000
    duration = 3.0
    samples = int(sample_rate * duration)
    
    # Generate some "speech-like" audio (just noise for testing)
    np.random.seed(42)
    audio = np.random.randn(samples).astype(np.float32) * 0.01
    
    # Convert to WAV bytes
    def float_to_wav_bytes(audio_float, sample_rate):
        """Convert float32 audio to WAV bytes."""
        # Normalize and convert to int16
        audio_int16 = (audio_float * 32767).astype(np.int16)
        
        # Create WAV header
        num_channels = 1
        bits_per_sample = 16
        byte_rate = sample_rate * num_channels * bits_per_sample // 8
        block_align = num_channels * bits_per_sample // 8
        data_size = len(audio_int16) * block_align
        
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
        
        return header + audio_int16.tobytes()
    
    wav_bytes = float_to_wav_bytes(audio, sample_rate)
    print(f"[Test] Created test audio: {len(wav_bytes)} bytes, {duration}s @ {sample_rate}Hz")
    
    # Run inference
    model = PersonaPlexModel()
    
    print("[Test] Checking health...")
    health = model.health_check.remote()
    print(f"[Test] Health: {health}")
    
    print("[Test] Getting available voices...")
    voices = model.get_available_voices.remote()
    print(f"[Test] Available voices: {voices}")
    
    print("[Test] Running inference...")
    result = model.run_offline_inference.remote(
        input_audio_bytes=wav_bytes,
        text_prompt="You are a helpful AI assistant. Respond briefly.",
        voice_prompt="NATF0.pt",
        temp_audio=0.8,
        temp_text=0.7,
        seed=42424242,
    )
    
    print(f"[Test] Inference complete!")
    print(f"[Test] Output audio: {len(result['audio_bytes'])} bytes")
    print(f"[Test] Transcript: {result['transcript'][:200]}...")
    print(f"[Test] Sample rate: {result['sample_rate']} Hz")
    
    return result


# =============================================================================
# WEB ENDPOINT FOR TESTING
# =============================================================================

@app.function(
    image=personaplex_image,
    gpu=GPU_CONFIG,
    volumes={MODEL_CACHE_PATH: model_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=300,
)
@modal.fastapi_endpoint(method="POST")
def inference_endpoint(item: dict):
    """
    HTTP endpoint for PersonaPlex inference.
    
    Request body:
    {
        "audio_base64": "...",  # Base64 encoded WAV audio
        "text_prompt": "...",   # Optional system prompt
        "voice_prompt": "NATF0.pt",  # Optional voice preset
    }
    
    Response:
    {
        "audio_base64": "...",  # Base64 encoded output WAV
        "transcript": "...",
    }
    """
    import base64
    
    # Decode input audio
    audio_base64 = item.get("audio_base64", "")
    if not audio_base64:
        return {"error": "Missing audio_base64"}
    
    audio_bytes = base64.b64decode(audio_base64)
    
    # Get parameters
    text_prompt = item.get("text_prompt", "You are a helpful AI assistant.")
    voice_prompt = item.get("voice_prompt", "NATF0.pt")
    
    # Run inference
    model = PersonaPlexModel()
    result = model.run_offline_inference.remote(
        input_audio_bytes=audio_bytes,
        text_prompt=text_prompt,
        voice_prompt=voice_prompt,
    )
    
    # Encode output
    output_base64 = base64.b64encode(result["audio_bytes"]).decode("utf-8")
    
    return {
        "audio_base64": output_base64,
        "transcript": result["transcript"],
        "sample_rate": result["sample_rate"],
    }


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # Local testing
    print("PersonaPlex Modal deployment")
    print("Commands:")
    print("  modal deploy modal_personaplex.py     - Deploy to Modal")
    print("  modal run modal_personaplex.py::test_offline_inference  - Run test")
