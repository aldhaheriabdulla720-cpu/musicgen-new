import io
import os
import base64
import torch
import numpy as np
import soundfile as sf
import runpod

from contextlib import nullcontext
from audiocraft.models import MusicGen

# -----------------------------
# Model init (GPU if available)
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# Optional perf tweaks
if DEVICE == "cuda":
    torch.set_float32_matmul_precision("high")

# Lazy/global singleton
_model = None

def get_model():
    global _model
    if _model is None:
        name = os.environ.get("MUSICGEN_MODEL", "facebook/musicgen-small")
        _model = MusicGen.get_pretrained(name)
        _model.to(DEVICE)
    return _model

# -----------------------------
# Utilities
# -----------------------------
def b64_wav_from_np(audio_np: np.ndarray, sample_rate: int = 32000) -> str:
    \"\"\"Convert numpy audio to base64-encoded WAV bytes.
    audio_np can be shape [T] or [C, T] with values in [-1, 1].
    \"\"\"
    if audio_np.ndim == 1:
        audio_np = audio_np[None, :]  # [1, T]
    # soundfile expects [T, C]
    audio_np = audio_np.T.astype(np.float32, copy=False)
    buf = io.BytesIO()
    sf.write(buf, audio_np, samplerate=sample_rate, format="WAV")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# -----------------------------
# Handler
# -----------------------------
def handler(event):
    \"\"\"RunPod handler for MusicGen.
    Expected event payload:
    {
      "input": {
        "prompt": "ambient lo-fi with soft pads",
        "duration": 10,
        "top_k": 250,
        "top_p": 0.0,
        "temperature": 1.0,
        "cfg_coef": 3.0
      }
    }
    \"\"\"
    inp = (event or {}).get("input", {})

    prompt = (inp.get("prompt") or "ambient background music").strip()
    # Guardrails for shorts: keep <= 15 seconds to control latency/cost
    try:
        duration = int(inp.get("duration", 10))
    except Exception:
        duration = 10
    duration = max(1, min(duration, 30))  # 1..30 sec

    # Optional generation params
    gen_kwargs = {}
    for k in ("top_k", "top_p", "temperature", "cfg_coef"):
        if k in inp and inp[k] is not None:
            gen_kwargs[k] = inp[k]

    model = get_model()
    model.set_generation_params(duration=duration, **gen_kwargs)

    # Half precision autocast when on CUDA for speed
    amp = torch.autocast(device_type="cuda", dtype=torch.float16) if DEVICE == "cuda" else nullcontext()

    with torch.no_grad(), amp:
        # model.generate accepts a list of prompts
        wav = model.generate([prompt])[0]  # Tensor [C, T] on DEVICE
        wav_np = wav.detach().cpu().numpy()

    audio_b64 = b64_wav_from_np(wav_np, sample_rate=32000)

    return {
        "ok": True,
        "device": DEVICE,
        "prompt": prompt,
        "duration": duration,
        "generation_params": {"duration": duration, **gen_kwargs},
        "mime_type": "audio/wav",
        "audio_base64": audio_b64
    }

# Start serverless
runpod.serverless.start({"handler": handler})
