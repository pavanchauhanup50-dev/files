import asyncio
import hashlib
import hmac
import io
import os
import subprocess
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np
import soundfile as sf
import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from supabase import Client, create_client

# =============================================================================
# Configuration (read exclusively from Hugging Face Spaces Secrets / Env Vars)
# =============================================================================
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
AD_CALLBACK_SECRET = os.environ.get("AD_CALLBACK_SECRET", "").strip()
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
    if o.strip()
]

DAILY_FREE_CHARS = 2000
AD_REWARD_CHARS = 500
MAX_ADS_PER_DAY = 5
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
CLONE_MIN_SECONDS = 5.0
CLONE_MAX_SECONDS = 10.0
KOKORO_SAMPLE_RATE = 24000
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}

# 50+ Official Kokoro v1.0 Voices (first character maps to Kokoro lang_code)
KOKORO_VOICES: list[dict[str, str]] = [
    # American English (a) - 20 voices
    {"id": "af_heart", "name": "Heart", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "af_alloy", "name": "Alloy", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "af_aoede", "name": "Aoede", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "af_bella", "name": "Bella", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "af_jessica", "name": "Jessica", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "af_kore", "name": "Kore", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "af_nicole", "name": "Nicole", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "af_nova", "name": "Nova", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "af_river", "name": "River", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "af_sarah", "name": "Sarah", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "af_sky", "name": "Sky", "lang": "en-US", "gender": "female", "lang_code": "a"},
    {"id": "am_adam", "name": "Adam", "lang": "en-US", "gender": "male", "lang_code": "a"},
    {"id": "am_echo", "name": "Echo", "lang": "en-US", "gender": "male", "lang_code": "a"},
    {"id": "am_eric", "name": "Eric", "lang": "en-US", "gender": "male", "lang_code": "a"},
    {"id": "am_fenrir", "name": "Fenrir", "lang": "en-US", "gender": "male", "lang_code": "a"},
    {"id": "am_liam", "name": "Liam", "lang": "en-US", "gender": "male", "lang_code": "a"},
    {"id": "am_michael", "name": "Michael", "lang": "en-US", "gender": "male", "lang_code": "a"},
    {"id": "am_onyx", "name": "Onyx", "lang": "en-US", "gender": "male", "lang_code": "a"},
    {"id": "am_puck", "name": "Puck", "lang": "en-US", "gender": "male", "lang_code": "a"},
    {"id": "am_santa", "name": "Santa", "lang": "en-US", "gender": "male", "lang_code": "a"},
    # British English (b) - 8 voices
    {"id": "bf_alice", "name": "Alice", "lang": "en-GB", "gender": "female", "lang_code": "b"},
    {"id": "bf_emma", "name": "Emma", "lang": "en-GB", "gender": "female", "lang_code": "b"},
    {"id": "bf_isabella", "name": "Isabella", "lang": "en-GB", "gender": "female", "lang_code": "b"},
    {"id": "bf_lily", "name": "Lily", "lang": "en-GB", "gender": "female", "lang_code": "b"},
    {"id": "bm_daniel", "name": "Daniel", "lang": "en-GB", "gender": "male", "lang_code": "b"},
    {"id": "bm_fable", "name": "Fable", "lang": "en-GB", "gender": "male", "lang_code": "b"},
    {"id": "bm_george", "name": "George", "lang": "en-GB", "gender": "male", "lang_code": "b"},
    {"id": "bm_lewis", "name": "Lewis", "lang": "en-GB", "gender": "male", "lang_code": "b"},
    # Hindi (h) - 4 voices
    {"id": "hf_alpha", "name": "Ananya", "lang": "hi-IN", "gender": "female", "lang_code": "h"},
    {"id": "hf_beta", "name": "Diya", "lang": "hi-IN", "gender": "female", "lang_code": "h"},
    {"id": "hm_omega", "name": "Aarav", "lang": "hi-IN", "gender": "male", "lang_code": "h"},
    {"id": "hm_psi", "name": "Kabir", "lang": "hi-IN", "gender": "male", "lang_code": "h"},
    # Spanish (e) - 3 voices
    {"id": "ef_dora", "name": "Dora", "lang": "es-ES", "gender": "female", "lang_code": "e"},
    {"id": "em_alex", "name": "Alex", "lang": "es-ES", "gender": "male", "lang_code": "e"},
    {"id": "em_santa", "name": "Mateo", "lang": "es-ES", "gender": "male", "lang_code": "e"},
    # French (f) - 1 voice
    {"id": "ff_siwis", "name": "Siwis", "lang": "fr-FR", "gender": "female", "lang_code": "f"},
    # Italian (i) - 2 voices
    {"id": "if_sara", "name": "Sara", "lang": "it-IT", "gender": "female", "lang_code": "i"},
    {"id": "im_nicola", "name": "Nicola", "lang": "it-IT", "gender": "male", "lang_code": "i"},
    # Brazilian Portuguese (p) - 3 voices
    {"id": "pf_dora", "name": "Clara", "lang": "pt-BR", "gender": "female", "lang_code": "p"},
    {"id": "pm_alex", "name": "Lucas", "lang": "pt-BR", "gender": "male", "lang_code": "p"},
    {"id": "pm_santa", "name": "Rafael", "lang": "pt-BR", "gender": "male", "lang_code": "p"},
    # Japanese (j) - 5 voices
    {"id": "jf_alpha", "name": "Sakura", "lang": "ja-JP", "gender": "female", "lang_code": "j"},
    {"id": "jf_gongitsune", "name": "Hana", "lang": "ja-JP", "gender": "female", "lang_code": "j"},
    {"id": "jf_nezumi", "name": "Yuki", "lang": "ja-JP", "gender": "female", "lang_code": "j"},
    {"id": "jf_tebukuro", "name": "Aoi", "lang": "ja-JP", "gender": "female", "lang_code": "j"},
    {"id": "jm_kumo", "name": "Kumo", "lang": "ja-JP", "gender": "male", "lang_code": "j"},
    # Mandarin Chinese (z) - 8 voices
    {"id": "zf_xiaobei", "name": "Xiaobei", "lang": "zh-CN", "gender": "female", "lang_code": "z"},
    {"id": "zf_xiaoni", "name": "Xiaoni", "lang": "zh-CN", "gender": "female", "lang_code": "z"},
    {"id": "zf_xiaoxiao", "name": "Xiaoxiao", "lang": "zh-CN", "gender": "female", "lang_code": "z"},
    {"id": "zf_xiaoyi", "name": "Xiaoyi", "lang": "zh-CN", "gender": "female", "lang_code": "z"},
    {"id": "zm_yunjian", "name": "Yunjian", "lang": "zh-CN", "gender": "male", "lang_code": "z"},
    {"id": "zm_yunxi", "name": "Yunxi", "lang": "zh-CN", "gender": "male", "lang_code": "z"},
    {"id": "zm_yunxia", "name": "Yunxia", "lang": "zh-CN", "gender": "male", "lang_code": "z"},
    {"id": "zm_yunyang", "name": "Yunyang", "lang": "zh-CN", "gender": "male", "lang_code": "z"},
]
VOICE_MAP: dict[str, dict[str, str]] = {v["id"]: v for v in KOKORO_VOICES}

# =============================================================================
# FastAPI App & Lazy Model Registry
# =============================================================================
app = FastAPI(title="VoxLab AI Voice Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Ad-Signature"],
    expose_headers=["X-Chars-Used", "X-Chars-Remaining", "X-Audio-Duration"],
)

_supabase_client: Client | None = None
_kokoro_pipelines: dict[str, Any] = {}
_chatterbox_model: Any = None
_model_lock = threading.Lock()
_inference_semaphore = asyncio.Semaphore(2)


def get_supabase() -> Client:
    global _supabase_client
    if _supabase_client is None:
        if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Supabase environment variables are not configured.",
            )
        _supabase_client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    return _supabase_client


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_kokoro_pipeline(lang_code: str):
    with _model_lock:
        if lang_code not in _kokoro_pipelines:
            from kokoro import KPipeline

            _kokoro_pipelines[lang_code] = KPipeline(lang_code=lang_code)
        return _kokoro_pipelines[lang_code]


def get_chatterbox_model():
    global _chatterbox_model
    with _model_lock:
        if _chatterbox_model is None:
            from chatterbox.tts import ChatterboxTTS

            _chatterbox_model = ChatterboxTTS.from_pretrained(device=get_device())
        return _chatterbox_model


# =============================================================================
# Auth & Supabase Wallet Helpers
# =============================================================================
def get_current_user_id(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization Bearer token.",
        )
    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Empty token.")
    sb = get_supabase()
    try:
        user_resp = sb.auth.get_user(token)
        if not user_resp or not user_resp.user:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token.")
        return str(user_resp.user.id)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unable to verify user session.",
        )


def _ensure_daily_free_refill(sb: Client, user_row: dict[str, Any]) -> dict[str, Any]:
    """Tops up free users to 2,000 chars every 24h UTC."""
    now_utc = datetime.now(timezone.utc)
    reset_raw = user_row.get("daily_free_reset_at")
    last_reset = (
        datetime.fromisoformat(reset_raw.replace("Z", "+00:00"))
        if isinstance(reset_raw, str)
        else now_utc
    )

    if now_utc - last_reset >= timedelta(hours=24):
        current_bal = int(user_row["char_balance"])
        new_bal = max(current_bal, DAILY_FREE_CHARS)
        delta = new_bal - current_bal

        updated = (
            sb.table("users")
            .update(
                {
                    "char_balance": new_bal,
                    "daily_free_reset_at": now_utc.isoformat(),
                }
            )
            .eq("id", user_row["id"])
            .eq("char_balance", current_bal)
            .execute()
        )
        if updated.data:
            user_row = updated.data[0]
            if delta > 0:
                sb.table("usage_logs").insert(
                    {
                        "user_id": user_row["id"],
                        "action_type": "daily_refill",
                        "chars_delta": delta,
                        "balance_after": new_bal,
                        "metadata": {"reason": "daily_2000_free_refill"},
                    }
                ).execute()
    return user_row


def deduct_characters(
    user_id: str,
    chars_needed: int,
    action_type: Literal["tts_studio", "voice_clone", "podcast"],
    voice_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> int:
    """Atomically deducts characters using optimistic concurrency check."""
    if chars_needed <= 0:
        raise HTTPException(status_code=400, detail="Text must contain at least 1 character.")

    sb = get_supabase()
    for _ in range(3):
        resp = sb.table("users").select("*").eq("id", user_id).limit(1).execute()
        if not resp.data:
            raise HTTPException(status_code=404, detail="User wallet not found.")

        user_row = _ensure_daily_free_refill(sb, resp.data[0])
        current_balance = int(user_row["char_balance"])

        if current_balance < chars_needed:
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=(
                    f"Insufficient characters. Required: {chars_needed}, "
                    f"available: {current_balance}. Watch an ad (+500 chars) or upgrade to Pro."
                ),
            )

        new_balance = current_balance - chars_needed
        update_resp = (
            sb.table("users")
            .update({"char_balance": new_balance})
            .eq("id", user_id)
            .eq("char_balance", current_balance)
            .execute()
        )
        if update_resp.data:
            sb.table("usage_logs").insert(
                {
                    "user_id": user_id,
                    "action_type": action_type,
                    "voice_id": voice_id,
                    "chars_delta": -chars_needed,
                    "balance_after": new_balance,
                    "metadata": metadata or {},
                }
            ).execute()
            return new_balance

    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="Concurrent wallet update detected. Please retry.",
    )


def refund_characters(user_id: str, chars_to_refund: int, reason: str) -> None:
    """Refunds characters if audio synthesis fails after deduction."""
    sb = get_supabase()
    for _ in range(3):
        resp = sb.table("users").select("char_balance").eq("id", user_id).limit(1).execute()
        if not resp.data:
            return
        current_balance = int(resp.data[0]["char_balance"])
        new_balance = current_balance + chars_to_refund
        updated = (
            sb.table("users")
            .update({"char_balance": new_balance})
            .eq("id", user_id)
            .eq("char_balance", current_balance)
            .execute()
        )
        if updated.data:
            sb.table("usage_logs").insert(
                {
                    "user_id": user_id,
                    "action_type": "admin_adjustment",
                    "chars_delta": chars_to_refund,
                    "balance_after": new_balance,
                    "metadata": {"reason": f"auto_refund:{reason}"},
                }
            ).execute()
            return


# =============================================================================
# Audio Processing Helpers
# =============================================================================
def _encode_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _synthesize_kokoro_sync(text: str, voice_id: str, speed: float) -> np.ndarray:
    voice_info = VOICE_MAP.get(voice_id)
    if not voice_info:
        raise HTTPException(status_code=400, detail=f"Unsupported Kokoro voice_id: {voice_id}")

    pipeline = get_kokoro_pipeline(voice_info["lang_code"])
    chunks: list[np.ndarray] = []
    for _, _, audio_chunk in pipeline(text, voice=voice_id, speed=speed, split_pattern=r"\n+"):
        if audio_chunk is not None and len(audio_chunk) > 0:
            chunks.append(np.asarray(audio_chunk, dtype=np.float32))

    if not chunks:
        raise RuntimeError("Kokoro produced empty audio.")
    return np.concatenate(chunks)


def _convert_to_validated_wav(raw_bytes: bytes, ext: str) -> tuple[str, float]:
    """Converts uploaded audio to mono 24kHz WAV via ffmpeg and validates 5–10s duration."""
    in_path = None
    out_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f_in:
            f_in.write(raw_bytes)
            in_path = f_in.name

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_out:
            out_path = f_out.name

        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                in_path,
                "-ac",
                "1",
                "-ar",
                "24000",
                "-f",
                "wav",
                out_path,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
            timeout=20,
        )
        if proc.returncode != 0:
            raise HTTPException(status_code=400, detail="Invalid or unreadable audio file.")

        info = sf.info(out_path)
        duration = float(info.duration)
        if duration < CLONE_MIN_SECONDS or duration > CLONE_MAX_SECONDS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Reference voice sample must be between {int(CLONE_MIN_SECONDS)} and "
                    f"{int(CLONE_MAX_SECONDS)} seconds (got {duration:.1f}s)."
                ),
            )
        return out_path, duration
    except HTTPException:
        if out_path and os.path.exists(out_path):
            os.unlink(out_path)
        raise
    except Exception:
        if out_path and os.path.exists(out_path):
            os.unlink(out_path)
        raise HTTPException(status_code=400, detail="Failed to decode audio file.")
    finally:
        if in_path and os.path.exists(in_path):
            os.unlink(in_path)


def _synthesize_chatterbox_sync(
    text: str,
    prompt_wav_path: str,
    exaggeration: float,
    cfg_weight: float,
) -> tuple[np.ndarray, int]:
    model = get_chatterbox_model()
    wav_tensor = model.generate(
        text=text,
        audio_prompt_path=prompt_wav_path,
        exaggeration=exaggeration,
        cfg_weight=cfg_weight,
    )
    audio_np = wav_tensor.squeeze().detach().cpu().numpy().astype(np.float32)
    return audio_np, int(model.sr)


# =============================================================================
# Request / Response Schemas
# =============================================================================
class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    voice_id: str = Field(default="af_heart")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class PodcastTurn(BaseModel):
    voice_id: str = Field(default="af_heart")
    text: str = Field(..., min_length=1, max_length=1500)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pause_ms: int = Field(default=500, ge=0, le=3000)


class PodcastRequest(BaseModel):
    title: str = Field(default="Untitled Episode", max_length=120)
    turns: list[PodcastTurn] = Field(..., min_length=1, max_length=30)


class AdRewardCallbackPayload(BaseModel):
    user_id: str = Field(..., min_length=10, max_length=64)
    transaction_id: str = Field(..., min_length=4, max_length=128)
    ad_network: str = Field(default="admob", max_length=40)


# =============================================================================
# Endpoints
# =============================================================================
@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": get_device(),
        "voices_count": len(KOKORO_VOICES),
    }


@app.get("/api/voices")
def list_voices():
    return {"count": len(KOKORO_VOICES), "voices": KOKORO_VOICES}


@app.post("/api/tts")
async def generate_tts(
    payload: TTSRequest,
    user_id: str = Depends(get_current_user_id),
):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be blank.")
    if payload.voice_id not in VOICE_MAP:
        raise HTTPException(status_code=400, detail=f"Unknown voice_id: {payload.voice_id}")

    char_cost = len(text)
    remaining = deduct_characters(
        user_id=user_id,
        chars_needed=char_cost,
        action_type="tts_studio",
        voice_id=payload.voice_id,
        metadata={"speed": payload.speed},
    )

    try:
        async with _inference_semaphore:
            audio = await asyncio.to_thread(
                _synthesize_kokoro_sync, text, payload.voice_id, payload.speed
            )
        wav_bytes = _encode_wav_bytes(audio, KOKORO_SAMPLE_RATE)
        duration = len(audio) / KOKORO_SAMPLE_RATE
    except HTTPException:
        refund_characters(user_id, char_cost, "tts_validation_error")
        raise
    except Exception:
        refund_characters(user_id, char_cost, "tts_inference_error")
        raise HTTPException(status_code=500, detail="TTS synthesis failed. Characters refunded.")

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="tts_output.wav"',
            "X-Chars-Used": str(char_cost),
            "X-Chars-Remaining": str(remaining),
            "X-Audio-Duration": f"{duration:.2f}",
        },
    )


@app.post("/api/podcast")
async def generate_podcast(
    payload: PodcastRequest,
    user_id: str = Depends(get_current_user_id),
):
    cleaned_turns: list[PodcastTurn] = []
    total_chars = 0
    for turn in payload.turns:
        clean_text = turn.text.strip()
        if not clean_text:
            continue
        if turn.voice_id not in VOICE_MAP:
            raise HTTPException(status_code=400, detail=f"Unknown voice_id: {turn.voice_id}")
        total_chars += len(clean_text)
        cleaned_turns.append(turn.model_copy(update={"text": clean_text}))

    if not cleaned_turns or total_chars == 0:
        raise HTTPException(status_code=400, detail="Podcast must contain at least one non-empty turn.")
    if total_chars > 15000:
        raise HTTPException(status_code=400, detail="Podcast script exceeds 15,000 character limit.")

    remaining = deduct_characters(
        user_id=user_id,
        chars_needed=total_chars,
        action_type="podcast",
        voice_id="multi_speaker",
        metadata={"title": payload.title, "turn_count": len(cleaned_turns)},
    )

    def _render_podcast_sync() -> np.ndarray:
        segments: list[np.ndarray] = []
        for idx, turn in enumerate(cleaned_turns):
            seg = _synthesize_kokoro_sync(turn.text, turn.voice_id, turn.speed)
            segments.append(seg)
            if idx < len(cleaned_turns) - 1 and turn.pause_ms > 0:
                silence_samples = int(KOKORO_SAMPLE_RATE * (turn.pause_ms / 1000.0))
                segments.append(np.zeros(silence_samples, dtype=np.float32))
        return np.concatenate(segments)

    try:
        async with _inference_semaphore:
            stitched = await asyncio.to_thread(_render_podcast_sync)
        wav_bytes = _encode_wav_bytes(stitched, KOKORO_SAMPLE_RATE)
        duration = len(stitched) / KOKORO_SAMPLE_RATE
    except HTTPException:
        refund_characters(user_id, total_chars, "podcast_validation_error")
        raise
    except Exception:
        refund_characters(user_id, total_chars, "podcast_inference_error")
        raise HTTPException(status_code=500, detail="Podcast rendering failed. Characters refunded.")

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="podcast_episode.wav"',
            "X-Chars-Used": str(total_chars),
            "X-Chars-Remaining": str(remaining),
            "X-Audio-Duration": f"{duration:.2f}",
        },
    )


@app.post("/api/voice-clone")
async def clone_voice_with_emotion(
    text: str = Form(..., min_length=1, max_length=2500),
    emotion: float = Form(default=0.5, ge=0.0, le=1.5),
    cfg_weight: float = Form(default=0.5, ge=0.1, le=1.0),
    reference_audio: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
):
    clean_text = text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be blank.")

    ext = os.path.splitext(reference_audio.filename or "")[1].lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format. Allowed: {', '.join(sorted(ALLOWED_AUDIO_EXTS))}",
        )

    raw_bytes = await reference_audio.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Reference audio exceeds 10 MB limit.")
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    prompt_wav_path, ref_duration = await asyncio.to_thread(
        _convert_to_validated_wav, raw_bytes, ext
    )

    char_cost = len(clean_text)
    try:
        remaining = deduct_characters(
            user_id=user_id,
            chars_needed=char_cost,
            action_type="voice_clone",
            voice_id="chatterbox_clone",
            metadata={
                "emotion": emotion,
                "cfg_weight": cfg_weight,
                "ref_duration_sec": round(ref_duration, 2),
            },
        )
    except Exception:
        if os.path.exists(prompt_wav_path):
            os.unlink(prompt_wav_path)
        raise

    try:
        async with _inference_semaphore:
            audio, sr = await asyncio.to_thread(
                _synthesize_chatterbox_sync, clean_text, prompt_wav_path, emotion, cfg_weight
            )
        wav_bytes = _encode_wav_bytes(audio, sr)
        duration = len(audio) / sr
    except Exception:
        refund_characters(user_id, char_cost, "chatterbox_inference_error")
        raise HTTPException(status_code=500, detail="Voice cloning failed. Characters refunded.")
    finally:
        if os.path.exists(prompt_wav_path):
            os.unlink(prompt_wav_path)

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="cloned_voice.wav"',
            "X-Chars-Used": str(char_cost),
            "X-Chars-Remaining": str(remaining),
            "X-Audio-Duration": f"{duration:.2f}",
        },
    )


def _credit_rewarded_ad(user_id: str, transaction_id: str, ad_network: str) -> dict[str, Any]:
    """Grants +500 chars idempotently per transaction_id, capped at 5 rewarded ads/day UTC."""
    sb = get_supabase()

    # Idempotency guard: block duplicate replay of the same ad transaction globally
    existing = (
        sb.table("usage_logs")
        .select("id")
        .eq("action_type", "ad_reward")
        .contains("metadata", {"transaction_id": transaction_id})
        .limit(1)
        .execute()
    )
    if existing.data:
        return {
            "status": "already_credited",
            "transaction_id": transaction_id,
            "chars_added": 0,
        }

    today_utc = datetime.now(timezone.utc).date().isoformat()

    for _ in range(3):
        resp = sb.table("users").select("*").eq("id", user_id).limit(1).execute()
        if not resp.data:
            raise HTTPException(status_code=404, detail="User not found.")

        row = resp.data[0]
        current_bal = int(row["char_balance"])
        ads_reset_date = str(row.get("ads_reset_date", ""))
        ads_today = int(row.get("ads_watched_today", 0)) if ads_reset_date == today_utc else 0

        if ads_today >= MAX_ADS_PER_DAY:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Daily rewarded ad limit reached ({MAX_ADS_PER_DAY}/{MAX_ADS_PER_DAY}).",
            )

        new_ads_today = ads_today + 1
        new_bal = current_bal + AD_REWARD_CHARS

        updated = (
            sb.table("users")
            .update(
                {
                    "char_balance": new_bal,
                    "ads_watched_today": new_ads_today,
                    "ads_reset_date": today_utc,
                }
            )
            .eq("id", user_id)
            .eq("char_balance", current_bal)
            .execute()
        )
        if updated.data:
            sb.table("usage_logs").insert(
                {
                    "user_id": user_id,
                    "action_type": "ad_reward",
                    "chars_delta": AD_REWARD_CHARS,
                    "balance_after": new_bal,
                    "metadata": {
                        "transaction_id": transaction_id,
                        "ad_network": ad_network,
                        "daily_count": new_ads_today,
                    },
                }
            ).execute()
            return {
                "status": "credited",
                "chars_added": AD_REWARD_CHARS,
                "char_balance": new_bal,
                "ads_watched_today": new_ads_today,
                "ads_remaining_today": MAX_ADS_PER_DAY - new_ads_today,
            }

    raise HTTPException(status_code=409, detail="Concurrent wallet update. Retry callback.")


def _verify_ad_signature(user_id: str, transaction_id: str, signature: str | None) -> None:
    if not AD_CALLBACK_SECRET:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AD_CALLBACK_SECRET is not configured on the server.",
        )
    if not signature:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing callback signature.",
        )
    expected = hmac.new(
        AD_CALLBACK_SECRET.encode("utf-8"),
        f"{user_id}:{transaction_id}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected, signature.strip()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid callback signature.",
        )


@app.post("/api/ads/reward-callback")
def rewarded_ad_callback_post(
    payload: AdRewardCallbackPayload,
    x_ad_signature: str | None = Header(default=None),
):
    """Server-to-server Rewarded Ad POST callback (HMAC-SHA256 verified)."""
    _verify_ad_signature(payload.user_id, payload.transaction_id, x_ad_signature)
    return _credit_rewarded_ad(payload.user_id, payload.transaction_id, payload.ad_network)


@app.get("/api/ads/reward-callback")
def rewarded_ad_callback_get(
    user_id: str = Query(..., min_length=10, max_length=64),
    transaction_id: str = Query(..., min_length=4, max_length=128),
    signature: str = Query(..., min_length=32, max_length=128),
    ad_network: str = Query(default="admob", max_length=40),
):
    """Server-to-server Rewarded Ad GET callback (compatible with SSV query callbacks)."""
    _verify_ad_signature(user_id, transaction_id, signature)
    return _credit_rewarded_ad(user_id, transaction_id, ad_network)
