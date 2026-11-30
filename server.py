#!/usr/bin/env python3
"""PaiVoice realtime core (extended for SiliconFlow / OpenAI-compatible ASR,
sentence-level streaming TTS, and WS query token).

Based on tianyupaipai-cmd/pai-voice (PolyForm Noncommercial 1.0.0).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import sys
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, urlparse

BASE_DIR = Path(__file__).resolve().parent


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


load_dotenv(BASE_DIR / ".env")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import aiohttp
import numpy as np  # noqa: F401
from vision import DIFF_THRESHOLD, Eyes
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

SAMPLE_RATE = 16_000
HOST = os.getenv("PAIVOICE_HOST", "127.0.0.1")
PORT = int(os.getenv("PAIVOICE_PORT", "8780"))
TOKEN = os.getenv("PAIVOICE_TOKEN", "")

ASR_PROVIDER = os.getenv("PAIVOICE_ASR_PROVIDER", "mock").strip().lower()
ASR_BASE_URL = os.getenv("PAIVOICE_ASR_BASE_URL", "").strip()
ASR_MODEL = os.getenv("PAIVOICE_ASR_MODEL", "").strip()
ASR_LANGUAGE = os.getenv("PAIVOICE_ASR_LANGUAGE", "").strip()
ASR_KEY = os.getenv("PAIVOICE_ASR_API_KEY") or os.getenv("GROQ_API_KEY", "")

TTS_PROVIDER = os.getenv("PAIVOICE_TTS_PROVIDER", "mock").strip().lower()
TTS_KEY = os.getenv("PAIVOICE_TTS_API_KEY") or os.getenv("ELEVENLABS_API_KEY", "")
ELEVEN_VOICE = os.getenv("PAIVOICE_ELEVEN_VOICE_ID", "").strip()
ELEVEN_MODEL = os.getenv("PAIVOICE_ELEVEN_MODEL", "eleven_flash_v2_5").strip()
ELEVEN_BASE_URL = os.getenv("PAIVOICE_ELEVEN_BASE_URL", "https://api.elevenlabs.io").rstrip("/")
TTS_SPLIT = os.getenv("PAIVOICE_TTS_SPLIT", "true").strip().lower() not in ("0", "false", "no")

ADAPTER_URL = os.getenv("PAIVOICE_ADAPTER_URL", "").strip()
ADAPTER_TOKEN = os.getenv("PAIVOICE_ADAPTER_TOKEN", "").strip()
MAX_TURN_SECONDS = int(os.getenv("PAIVOICE_MAX_TURN_SECONDS", "60"))
RESUME_WINDOW = float(os.getenv("PAIVOICE_RESUME_SECONDS", "60"))

EYE_FILE = os.getenv("PAIVOICE_EYE_FILE", "/tmp/paivoice-eye-latest.jpg")
COMP_ABSENT_SECS = int(os.getenv("PAIVOICE_COMPANION_ABSENT_SECONDS", "120"))
COMP_NUDGE_COOLDOWN = int(os.getenv("PAIVOICE_COMPANION_NUDGE_SECONDS", "120"))
COMP_STILL_SECS = int(os.getenv("PAIVOICE_COMPANION_STILL_SECONDS", "1800"))
COMP_ASSESS_MIN = int(os.getenv("PAIVOICE_COMPANION_ASSESS_MIN_SECONDS", "60"))
COMP_ASSESS_MAX = int(os.getenv("PAIVOICE_COMPANION_ASSESS_MAX_SECONDS", "300"))
COMP_DIFF_MULT = float(os.getenv("PAIVOICE_COMPANION_DIFF_MULT", "2"))
SCREEN_STORY_SECS = float(os.getenv("PAIVOICE_SCREEN_STORY_SECONDS", "10"))
SCREEN_STORY_FRAMES = int(os.getenv("PAIVOICE_SCREEN_STORY_FRAMES", "5"))
FILM_STORY_SECS = float(os.getenv("PAIVOICE_FILM_STORY_SECONDS", "60"))
FILM_STORY_FRAMES = int(os.getenv("PAIVOICE_FILM_STORY_FRAMES", "8"))
FILM_MAX_CHARS = int(os.getenv("PAIVOICE_FILM_MAX_CHARS", "400"))


def wav(pcm: bytes) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm)
    return buffer.getvalue()


def split_sentences(text: str) -> list[str]:
    """Split reply into natural chunks so the first sentence starts playing quickly."""
    clean = text.strip()
    if not clean or not TTS_SPLIT or len(clean) <= 18:
        return [clean] if clean else []

    raw_parts = [p.strip() for p in re.split(r"(?<=[。！？!?…\n])\s*", clean) if p.strip()]
    if len(raw_parts) <= 1:
        raw_parts = [p.strip() for p in re.split(r"(?<=[，,；;])\s*", clean) if p.strip()]

    chunks: list[str] = []
    buf = ""
    for part in raw_parts:
        if not chunks:
            # First chunk: emit as soon as it's reasonably speakable (>= 6 chars)
            buf = (buf + part) if not buf else (buf + part)
            if len(buf) >= 6:
                chunks.append(buf)
                buf = ""
        else:
            if buf and len(buf) + len(part) > 45:
                chunks.append(buf)
                buf = part
            else:
                buf = buf + part
    if buf:
        if chunks and len(buf) < 5:
            chunks[-1] += buf
        else:
            chunks.append(buf)
    return chunks or [clean]


def resolve_asr_endpoint() -> tuple[str, str]:
    if ASR_BASE_URL:
        url = ASR_BASE_URL.rstrip("/")
        if not url.endswith("/audio/transcriptions"):
            url = url + "/audio/transcriptions"
    elif ASR_PROVIDER == "groq":
        url = "https://api.groq.com/openai/v1/audio/transcriptions"
    else:
        url = "https://api.siliconflow.cn/v1/audio/transcriptions"

    if ASR_MODEL:
        model = ASR_MODEL
    elif ASR_PROVIDER == "groq":
        model = os.getenv("PAIVOICE_GROQ_ASR_MODEL", "whisper-large-v3-turbo")
    else:
        model = "FunAudioLLM/SenseVoiceSmall"
    return url, model


async def transcribe(http: aiohttp.ClientSession, pcm: bytes) -> str:
    if ASR_PROVIDER == "mock":
        return ""
    if not ASR_KEY:
        raise RuntimeError("ASR API key is not configured")
    url, model = resolve_asr_endpoint()
    form = aiohttp.FormData()
    form.add_field("file", wav(pcm), filename="turn.wav", content_type="audio/wav")
    form.add_field("model", model)
    if ASR_LANGUAGE:
        form.add_field("language", ASR_LANGUAGE)
    headers = {"Authorization": f"Bearer {ASR_KEY}"}
    async with http.post(url, data=form, headers=headers, timeout=aiohttp.ClientTimeout(total=30)) as response:
        if response.status != 200:
            raise RuntimeError(f"ASR request failed ({response.status})")
        data = await response.json(content_type=None)
        return str(data.get("text", "")).strip()


async def request_reply(http: aiohttp.ClientSession, turn: dict) -> str:
    if not ADAPTER_URL:
        return f"我听见了：{turn['transcript']}" if turn["transcript"] else "我没有听清楚。"
    headers = {"content-type": "application/json"}
    if ADAPTER_TOKEN:
        headers["authorization"] = f"Bearer {ADAPTER_TOKEN}"
    async with http.post(
        ADAPTER_URL.rstrip("/") + "/turn",
        json=turn,
        headers=headers,
        timeout=aiohttp.ClientTimeout(total=120),
    ) as response:
        if response.status != 200:
            raise RuntimeError(f"Adapter request failed ({response.status})")
        result = await response.json(content_type=None)
    return str(result.get("reply", "")).strip()


async def synthesize(http: aiohttp.ClientSession, text: str) -> bytes | None:
    if TTS_PROVIDER == "mock" or not text:
        return None
    if TTS_PROVIDER != "elevenlabs" or not TTS_KEY or not ELEVEN_VOICE:
        raise RuntimeError("TTS provider is not configured")
    headers = {"xi-api-key": TTS_KEY, "accept": "audio/mpeg", "content-type": "application/json"}
    body = {"text": text, "model_id": ELEVEN_MODEL}
    url = f"{ELEVEN_BASE_URL}/v1/text-to-speech/{ELEVEN_VOICE}/stream"
    async with http.post(url, headers=headers, json=body, timeout=aiohttp.ClientTimeout(total=60)) as response:
        if response.status != 200:
            raise RuntimeError(f"TTS request failed ({response.status})")
        return await response.read()


def save_eye_file(jpeg: bytes) -> None:
    try:
        with open(EYE_FILE + ".tmp", "wb") as f:
            f.write(jpeg)
        os.replace(EYE_FILE + ".tmp", EYE_FILE)
    except OSError:
        pass


def remove_eye_file() -> None:
    for path in (EYE_FILE, EYE_FILE + ".tmp"):
        try:
            os.unlink(path)
        except OSError:
            pass


async def notify_adapter(http: aiohttp.ClientSession, event: dict) -> None:
    if not ADAPTER_URL:
        return
    headers = {"content-type": "application/json"}
    if ADAPTER_TOKEN:
        headers["authorization"] = f"Bearer {ADAPTER_TOKEN}"
    try:
        async with http.post(
            ADAPTER_URL.rstrip("/") + "/event",
            json=event,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=15),
        ) as response:
            await response.read()
    except Exception:
        pass


@dataclass
class Call:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    audio: bytearray = field(default_factory=bytearray)
    active: bool = False
    generation: int = 0
    video: bool = False
    video_mode: str = "live"
    eyes: Eyes = field(default_factory=Eyes)
    comp: dict = field(default_factory=dict)
    screen_buf: list = field(default_factory=list)
    screen_story_at: float = 0.0
    camera_mode: str = "live"
    ws: object = None
    detached_at: float = 0.0
    end_task: object = None
    ended: bool = False
    watch_title: str = ""
    interrupts: int = 0
    speak_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def companion_reset(self) -> None:
        self.comp = {
            "present": None,
            "absent_since": 0.0,
            "left_reported": False,
            "last_nudge": 0.0,
            "last_assess": 0.0,
            "still_since": time.time(),
            "reminders": 0,
        }

    def begin_turn(self) -> None:
        self.active = True
        self.audio.clear()

    def end_turn(self) -> bytes:
        self.active = False
        max_bytes = SAMPLE_RATE * 2 * MAX_TURN_SECONDS
        return bytes(self.audio[-max_bytes:])


CALLS: dict[str, Call] = {}


async def send(ws, message: dict) -> None:
    if ws is None:
        return
    try:
        await ws.send(json.dumps(message, ensure_ascii=False))
    except Exception:
        pass


async def end_call(call: Call, http: aiohttp.ClientSession | None, reason: str) -> None:
    if call.ended:
        return
    call.ended = True
    CALLS.pop(call.id, None)
    if call.end_task and call.end_task is not asyncio.current_task():
        call.end_task.cancel()
    remove_eye_file()
    try:
        if http is not None and not http.closed:
            await notify_adapter(http, {"type": "call_end", "call_session_id": call.id, "reason": reason})
        else:
            async with aiohttp.ClientSession() as h:
                await notify_adapter(h, {"type": "call_end", "call_session_id": call.id, "reason": reason})
    except Exception:
        pass


async def end_later(call: Call) -> None:
    try:
        await asyncio.sleep(RESUME_WINDOW)
    except asyncio.CancelledError:
        return
    if call.ws is None and not call.ended:
        await end_call(call, None, "disconnected")


async def answer_turn(ws, call: Call, http: aiohttp.ClientSession, pcm: bytes, supplied_text: str = "") -> None:
    if not pcm and not supplied_text:
        await send(call.ws, {"type": "nothing_heard"})
        return
    turn_id = uuid.uuid4().hex
    try:
        transcript = supplied_text or await transcribe(http, pcm)
        if not transcript:
            await send(call.ws, {"type": "nothing_heard"})
            return
        await send(call.ws, {"type": "transcript", "call_session_id": call.id, "turn_id": turn_id, "text": transcript})
        turn = {"call_session_id": call.id, "turn_id": turn_id, "transcript": transcript}
        if call.video and call.eyes.last_observation:
            turn["observation"] = call.eyes.last_observation
        reply = await request_reply(http, turn)
        if not reply:
            return
        async with call.speak_lock:
            heard = call.interrupts
            call.generation += 1
            generation = call.generation
            await send(call.ws, {"type": "reply_text", "generation_id": generation, "turn_id": turn_id, "text": reply})
            sentences = split_sentences(reply)
            # Pipelined synthesis: launch next sentence while sending current one
            tasks = [asyncio.create_task(synthesize(http, s)) for s in sentences]
            try:
                for task in tasks:
                    if call.interrupts != heard or call.ended:
                        break
                    audio = await task
                    if audio and call.interrupts == heard and not call.ended:
                        await send(
                            call.ws,
                            {"type": "audio", "generation_id": generation, "data": base64.b64encode(audio).decode("ascii")},
                        )
                        await send(call.ws, {"type": "audio_sentence_end", "generation_id": generation})
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
            await send(call.ws, {"type": "generation_end", "generation_id": generation})
    except Exception as error:
        await send(call.ws, {"type": "error", "error": str(error)})
    finally:
        await send(call.ws, {"type": "state", "mode": "listening"})


def extract_query_token(ws) -> str:
    req = getattr(ws, "request", None)
    path = getattr(req, "path", "") if req is not None else getattr(ws, "path", "")
    qs = parse_qs(urlparse(path).query)
    vals = qs.get("token")
    return vals[0] if vals else ""


async def session(ws) -> None:
    query_token = extract_query_token(ws)
    call = Call()
    explicit = False
    async with aiohttp.ClientSession() as http:
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    if call.active:
                        call.audio.extend(raw)
                    continue
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                kind = event.get("type")
                if kind == "start":
                    provided = str(event.get("token") or query_token or "")
                    if TOKEN and provided != TOKEN:
                        await send(ws, {"type": "error", "error": "口令不对，请点右上角设置检查访问口令"})
                        await ws.close(code=4001, reason="Unauthorized")
                        return
                    old = CALLS.get(str(event.get("resume") or ""))
                    if old is not None and not old.ended:
                        gap = round(time.time() - old.detached_at, 1) if old.ws is None else 0.0
                        prev, old.ws = old.ws, ws
                        if old.end_task:
                            old.end_task.cancel()
                            old.end_task = None
                        old.active, old.audio = False, bytearray()
                        call = old
                        if prev is not None and prev is not ws:
                            try:
                                await prev.close(code=4000, reason="replaced by a new connection")
                            except Exception:
                                pass
                        await send(
                            ws,
                            {
                                "type": "state",
                                "call_session_id": call.id,
                                "mode": "listening",
                                "resumed": True,
                                "video": call.video,
                                "video_mode": call.video_mode,
                                "watch_title": call.watch_title,
                            },
                        )
                        await notify_adapter(http, {"type": "call_resumed", "call_session_id": call.id, "gap_s": gap})
                    else:
                        call.ws = ws
                        CALLS[call.id] = call
                        await send(ws, {"type": "state", "call_session_id": call.id, "mode": "listening"})
                        await notify_adapter(http, {"type": "call_start", "call_session_id": call.id})
                elif kind == "speech_start":
                    call.begin_turn()
                elif kind == "speech_end":
                    pcm = call.end_turn()
                    await send(ws, {"type": "state", "mode": "thinking"})
                    asyncio.create_task(answer_turn(ws, call, http, pcm))
                elif kind == "text":
                    await send(ws, {"type": "state", "mode": "thinking"})
                    asyncio.create_task(answer_turn(ws, call, http, b"", str(event.get("text", ""))))
                elif kind == "interrupt":
                    call.interrupts += 1
                    call.generation += 1
                    await send(ws, {"type": "interrupted"})
                elif kind == "hangup":
                    explicit = True
                    return
        except ConnectionClosed:
            pass
        finally:
            if explicit:
                await end_call(call, http, "hangup")
            elif call.ws is ws and not call.ended and call.id in CALLS:
                call.ws, call.detached_at, call.active = None, time.time(), False
                call.end_task = asyncio.create_task(end_later(call))
                try:
                    await notify_adapter(
                        http, {"type": "call_dropped", "call_session_id": call.id, "resume_s": RESUME_WINDOW}
                    )
                except Exception:
                    pass


async def main() -> None:
    async with serve(session, HOST, PORT, max_size=None):
        print(f"PaiVoice listening on ws://{HOST}:{PORT}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
