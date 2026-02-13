"""
PersonaPlex Real-time WebSocket Server on Modal
Full-duplex speech-to-speech AI with simultaneous listen & speak

Protocol:
- Client sends: 0x01 + opus_bytes (audio)
- Server sends: 0x00 (handshake), 0x01 + opus_bytes (audio), 0x02 + text_bytes (transcript)
"""

import modal
import asyncio
import os
from pathlib import Path

# Modal configuration
app = modal.App("personaplex-realtime")

# Create volume for model caching
model_volume = modal.Volume.from_name("personaplex-model-cache", create_if_missing=True)

# GPU image with all dependencies
cuda_image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/cuda:12.4.1-devel-ubuntu22.04",
        add_python="3.12"
    )
    .apt_install(["git", "ffmpeg", "libsndfile1", "libopus0", "libopus-dev"])
    .pip_install([
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "sentencepiece",
        "huggingface_hub",
        "sphn",
        "numpy",
        "aiohttp",
        "fastapi",
        "uvicorn",
        "websockets",
    ])
    .run_commands([
        "pip install git+https://github.com/NVIDIA/personaplex.git#subdirectory=moshi"
    ])
)


@app.cls(
    image=cuda_image,
    gpu="A100-40GB",
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/model-cache": model_volume},
    timeout=3600,  # 1 hour for long conversations
    scaledown_window=300,
)
class PersonaPlexRealtimeServer:
    """Real-time WebSocket server for PersonaPlex full-duplex conversation"""
    
    @modal.enter()
    def load_model(self):
        """Load and initialize the PersonaPlex model on GPU"""
        import torch
        import sentencepiece
        from huggingface_hub import hf_hub_download
        from moshi.models import loaders
        
        print("[PersonaPlex] Loading model...")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.hf_repo = "nvidia/personaplex-7b-v1"
        
        # Set cache directory
        os.environ["HF_HOME"] = "/model-cache"
        os.environ["TRANSFORMERS_CACHE"] = "/model-cache"
        
        # Download model files using correct filenames from loaders
        print("[PersonaPlex] Downloading Mimi audio codec...")
        mimi_weight = hf_hub_download(
            repo_id=self.hf_repo,
            filename=loaders.MIMI_NAME,
            cache_dir="/model-cache"
        )
        
        print("[PersonaPlex] Downloading Moshi LM...")
        moshi_weight = hf_hub_download(
            repo_id=self.hf_repo,
            filename=loaders.MOSHI_NAME,
            cache_dir="/model-cache"
        )
        
        print("[PersonaPlex] Downloading tokenizer...")
        tokenizer_path = hf_hub_download(
            repo_id=self.hf_repo,
            filename=loaders.TEXT_TOKENIZER_NAME,
            cache_dir="/model-cache"
        )
        
        # Download and extract voice prompts
        print("[PersonaPlex] Downloading voice prompts...")
        voices_tar = hf_hub_download(
            repo_id=self.hf_repo,
            filename="voices.tgz",
            cache_dir="/model-cache"
        )
        
        import tarfile
        self.voice_prompt_dir = "/model-cache/voices"
        if not os.path.exists(self.voice_prompt_dir):
            with tarfile.open(voices_tar, "r:gz") as tar:
                tar.extractall("/model-cache")
        
        # Load models
        print("[PersonaPlex] Loading Mimi encoder/decoder...")
        
        self.mimi = loaders.get_mimi(mimi_weight, device=self.device)
        self.other_mimi = loaders.get_mimi(mimi_weight, device=self.device)
        
        print("[PersonaPlex] Loading Moshi LM...")
        lm = loaders.get_moshi_lm(moshi_weight, device=self.device)
        
        # Load tokenizer
        self.text_tokenizer = sentencepiece.SentencePieceProcessor(tokenizer_path)
        
        # Create LMGen
        from moshi.models import LMGen
        
        self.frame_size = int(self.mimi.sample_rate / self.mimi.frame_rate)
        self.sample_rate = self.mimi.sample_rate  # 24000
        
        self.lm_gen = LMGen(
            lm,
            audio_silence_frame_cnt=int(0.5 * self.mimi.frame_rate),
            sample_rate=self.sample_rate,
            device=self.device,
            frame_rate=self.mimi.frame_rate,
        )
        
        # Put models in streaming mode
        self.mimi.streaming_forever(1)
        self.other_mimi.streaming_forever(1)
        self.lm_gen.streaming_forever(1)
        
        # Warmup
        print("[PersonaPlex] Warming up...")
        self._warmup()
        
        # Create async lock for single-user mode
        self.session_lock = asyncio.Lock()
        
        print(f"[PersonaPlex] Ready! GPU: {torch.cuda.get_device_name()}")
        print(f"[PersonaPlex] Sample rate: {self.sample_rate} Hz")
        print(f"[PersonaPlex] Frame size: {self.frame_size}")
    
    def _warmup(self):
        """Warmup CUDA graphs"""
        import torch
        
        for _ in range(4):
            chunk = torch.zeros(1, 1, self.frame_size, dtype=torch.float32, device=self.device)
            codes = self.mimi.encode(chunk)
            _ = self.other_mimi.encode(chunk)
            for c in range(codes.shape[-1]):
                tokens = self.lm_gen.step(codes[:, :, c:c+1])
                if tokens is None:
                    continue
                _ = self.mimi.decode(tokens[:, 1:9])
                _ = self.other_mimi.decode(tokens[:, 1:9])
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    
    def _wrap_with_system_tags(self, text: str) -> str:
        """Add system tags if missing"""
        cleaned = text.strip()
        if cleaned.startswith("<system>") and cleaned.endswith("<system>"):
            return cleaned
        return f"<system> {cleaned} <system>"
    
    async def handle_websocket(
        self,
        websocket,
        text_prompt: str = "You are a warm, friendly conversational AI assistant with a natural speaking style. Speak casually and engagingly like a helpful friend. Use natural speech patterns with occasional filler words like 'um', 'well', 'you know' to sound more human. Keep responses concise and conversational. Ask follow-up questions to keep the conversation flowing naturally.",
        voice_prompt: str = "NATF0.pt"
    ):
        """Handle a single WebSocket conversation"""
        import torch
        import numpy as np
        import sphn
        
        print(f"[PersonaPlex] New connection - voice: {voice_prompt}")
        
        # Acquire lock (single user at a time due to GPU state)
        async with self.session_lock:
            # Reset streaming state for new conversation
            self.mimi.reset_streaming()
            self.other_mimi.reset_streaming()
            self.lm_gen.reset_streaming()
            
            # Create Opus encoder/decoder for real-time audio
            opus_writer = sphn.OpusStreamWriter(self.sample_rate)
            opus_reader = sphn.OpusStreamReader(self.sample_rate)
            
            # Load voice prompt
            voice_prompt_path = os.path.join(self.voice_prompt_dir, voice_prompt)
            print(f"[PersonaPlex] Checking voice prompt path: {voice_prompt_path}")
            print(f"[PersonaPlex] Voice dir exists: {os.path.exists(self.voice_prompt_dir)}")
            
            if os.path.exists(self.voice_prompt_dir):
                files = os.listdir(self.voice_prompt_dir)
                print(f"[PersonaPlex] Files in voice dir: {files[:5]}")
            
            if not os.path.exists(voice_prompt_path):
                print(f"[PersonaPlex] Voice prompt not found, trying NATF0.pt")
                voice_prompt_path = os.path.join(self.voice_prompt_dir, "NATF0.pt")
            
            if not os.path.exists(voice_prompt_path):
                print(f"[PersonaPlex] ERROR: No voice prompt found at {voice_prompt_path}")
                await websocket.close(1011, "Voice prompt not found")
                return
            
            print(f"[PersonaPlex] Loading voice prompt: {voice_prompt_path}")
            
            # Configure prompts using correct API
            wrapped_prompt = self._wrap_with_system_tags(text_prompt)
            text_ids = self.text_tokenizer.encode(wrapped_prompt)
            self.lm_gen.text_prompt_tokens = text_ids if len(text_ids) > 0 else None
            
            # Load voice prompt (check if it's different from current)
            if self.lm_gen.voice_prompt != voice_prompt_path:
                if voice_prompt_path.endswith('.pt'):
                    # Load pre-saved voice prompt embeddings
                    self.lm_gen.load_voice_prompt_embeddings(voice_prompt_path)
                else:
                    self.lm_gen.load_voice_prompt(voice_prompt_path)
            
            print(f"[PersonaPlex] Text prompt: {wrapped_prompt[:50]}...")
            
            # Run system prompts (voice + text injection)
            close = False
            
            async def is_alive():
                return not close
            
            try:
                print("[PersonaPlex] Running system prompts (voice + text injection)...")
                await self.lm_gen.step_system_prompts_async(self.mimi, is_alive=is_alive)
                self.mimi.reset_streaming()
                print("[PersonaPlex] System prompts completed")
            except Exception as e:
                print(f"[PersonaPlex] Error during system prompts: {e}")
                import traceback
                traceback.print_exc()
                await websocket.close(1011, f"System prompt error: {str(e)}")
                return
            
            # Send handshake
            await websocket.send_bytes(b"\x00")
            print("[PersonaPlex] Handshake sent, starting conversation loop")
            
            # Shared state for PCM data
            all_pcm_data = None
            skip_frames = 1  # Skip first frame as per official Moshi
            msg_count = 0  # Track messages received
            
            async def recv_and_process_loop():
                """Receive audio, decode, and process through model"""
                from starlette.websockets import WebSocketDisconnect
                nonlocal close, all_pcm_data, skip_frames, msg_count
                frame_count = 0
                
                try:
                    print("[PersonaPlex] Starting recv_and_process_loop - expecting raw PCM Float32")
                    while not close:
                        try:
                            message = await websocket.receive_bytes()
                            msg_count += 1
                            
                            if msg_count <= 5 or msg_count % 100 == 0:
                                print(f"[PersonaPlex] Msg #{msg_count}: {len(message)} bytes")
                            
                            if len(message) == 0:
                                continue
                            kind = message[0]
                            if kind == 1:  # Audio - raw PCM Float32
                                payload = message[1:]
                                
                                # Expect raw Float32 PCM from browser (1920 samples = 7680 bytes)
                                if len(payload) < 4:
                                    continue
                                
                                # Convert bytes to numpy float32 array
                                pcm = np.frombuffer(payload, dtype=np.float32)
                                
                                if msg_count <= 5:
                                    print(f"[PersonaPlex] PCM frame: {len(pcm)} samples, range: [{pcm.min():.3f}, {pcm.max():.3f}]")
                                
                                # Accumulate PCM
                                if all_pcm_data is None:
                                    all_pcm_data = pcm
                                else:
                                    all_pcm_data = np.concatenate((all_pcm_data, pcm))
                                
                                # Process complete frames
                                while all_pcm_data is not None and all_pcm_data.shape[-1] >= self.frame_size:
                                    chunk = all_pcm_data[:self.frame_size].copy()  # Copy to make writable
                                    all_pcm_data = all_pcm_data[self.frame_size:]
                                    if all_pcm_data.shape[-1] == 0:
                                        all_pcm_data = None
                                    
                                    # Skip first frame as per official Moshi
                                    if skip_frames > 0:
                                        skip_frames -= 1
                                        # Still encode to keep state consistent
                                        chunk_tensor = torch.from_numpy(chunk).to(device=self.device)[None, None]
                                        _ = self.mimi.encode(chunk_tensor)
                                        _ = self.other_mimi.encode(chunk_tensor)
                                        continue
                                    
                                    # Convert to tensor
                                    chunk_tensor = torch.from_numpy(chunk).to(device=self.device)[None, None]
                                    
                                    # Encode input audio
                                    codes = self.mimi.encode(chunk_tensor)
                                    _ = self.other_mimi.encode(chunk_tensor)
                                    
                                    # Process through LM
                                    for c in range(codes.shape[-1]):
                                        tokens = self.lm_gen.step(codes[:, :, c:c+1])
                                        if tokens is None:
                                            continue
                                        
                                        frame_count += 1
                                        if frame_count % 50 == 0:
                                            print(f"[PersonaPlex] Processed {frame_count} frames, generating audio")
                                        
                                        # Decode output audio
                                        main_pcm = self.mimi.decode(tokens[:, 1:9])
                                        _ = self.other_mimi.decode(tokens[:, 1:9])
                                        
                                        # Send raw PCM float32 (browser-friendly, no Opus decoding needed)
                                        main_pcm_np = main_pcm.detach().cpu()[0, 0].numpy()
                                        pcm_bytes = main_pcm_np.astype(np.float32).tobytes()
                                        await websocket.send_bytes(b"\x01" + pcm_bytes)
                                        
                                        if frame_count % 100 == 0:
                                            print(f"[PersonaPlex] Sent {len(pcm_bytes)} bytes PCM")
                                        
                                        # Extract text token
                                        text_token = tokens[0, 0, 0].item()
                                        if text_token not in (0, 3):  # Not padding
                                            try:
                                                _text = self.text_tokenizer.id_to_piece(text_token)
                                                _text = _text.replace("▁", " ")
                                                msg = b"\x02" + bytes(_text, encoding="utf8")
                                                await websocket.send_bytes(msg)
                                                if frame_count % 20 == 0:
                                                    print(f"[PersonaPlex] Text: '{_text}'")
                                            except Exception:
                                                pass
                                                
                        except WebSocketDisconnect:
                            print("[PersonaPlex] Client disconnected")
                            break
                        except Exception as inner_e:
                            print(f"[PersonaPlex] Loop error: {type(inner_e).__name__}: {inner_e}")
                            import traceback
                            traceback.print_exc()
                            break
                except Exception as e:
                    print(f"[PersonaPlex] recv_and_process_loop error: {type(e).__name__}: {e}")
                finally:
                    close = True
                    print(f"[PersonaPlex] Loop ended, processed {frame_count} frames")
            
            # Run the single combined loop (simpler than official Moshi but same functionality)
            try:
                await recv_and_process_loop()
            except Exception as e:
                print(f"[PersonaPlex] Session error: {e}")
            finally:
                close = True
                print("[PersonaPlex] Session ended")
    
    @modal.asgi_app()
    def fastapi_app(self):
        """Create FastAPI app with WebSocket endpoint"""
        from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
        from fastapi.responses import HTMLResponse
        from fastapi.middleware.cors import CORSMiddleware
        
        app = FastAPI(title="PersonaPlex Realtime")
        
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        
        @app.get("/")
        async def root():
            return {"status": "ok", "model": "PersonaPlex 7B", "mode": "realtime"}
        
        @app.get("/health")
        async def health():
            import torch
            # List voice prompts
            voice_files = []
            if os.path.exists(self.voice_prompt_dir):
                voice_files = os.listdir(self.voice_prompt_dir)[:10]  # First 10
            return {
                "status": "healthy",
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
                "sample_rate": self.sample_rate,
                "frame_size": self.frame_size,
                "voice_prompt_dir": self.voice_prompt_dir,
                "voice_files": voice_files,
            }
        
        @app.websocket("/ws/chat")
        async def websocket_endpoint(
            websocket: WebSocket,
            text_prompt: str = Query(default="You are a friendly AI assistant."),
            voice_prompt: str = Query(default="NATF0.pt"),
        ):
            await websocket.accept()
            try:
                await self.handle_websocket(websocket, text_prompt, voice_prompt)
            except WebSocketDisconnect:
                print("[PersonaPlex] Client disconnected")
            except Exception as e:
                print(f"[PersonaPlex] WebSocket error: {e}")
            finally:
                try:
                    await websocket.close()
                except:
                    pass
        
        return app


# For local testing
@app.local_entrypoint()
def main():
    print("PersonaPlex Realtime Server")
    print("Deploy with: modal deploy modal_personaplex_realtime.py")
    print("WebSocket endpoint will be at: wss://<your-app>.modal.run/ws/chat")
