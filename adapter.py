#!/usr/bin/env python3
"""Lightweight HTTP VoiceAdapter for PaiVoice -> OpenAI-compatible Chat Completions API."""

from __future__ import annotations

import os
import re
from collections import OrderedDict
from pathlib import Path

import aiohttp
from aiohttp import web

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

ADAPTER_HOST = os.getenv("PAIVOICE_ADAPTER_HOST", "127.0.0.1")
ADAPTER_PORT = int(os.getenv("PAIVOICE_ADAPTER_PORT", "8791"))
ADAPTER_TOKEN = os.getenv("PAIVOICE_ADAPTER_TOKEN", "").strip()

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.8"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "300"))

PERSONA_FILE = Path(os.getenv("PERSONA_FILE", str(BASE_DIR / "persona.txt")))
MEMORY_FILE = os.getenv("MEMORY_FILE", "").strip()
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "20"))
MAX_SESSIONS = 32

VOICE_STYLE_PROMPT = (
    "【实时语音通话规则】你现在正在和对方实时语音通话。"
    "请直接用自然、口语化的中文回复，像真人在耳边打电话一样。"
    "每次回复控制在两到四句以内，节奏干脆温暖，不要使用 Markdown 格式、列表编号、代码块、星号、括号里的动作描写或任何方括号音效标签。"
)

SESSIONS: OrderedDict[str, list[dict[str, str]]] = OrderedDict()


def build_chat_url() -> str:
    if not LLM_BASE_URL:
        raise RuntimeError("LLM_BASE_URL is not configured")
    if LLM_BASE_URL.endswith("/chat/completions"):
        return LLM_BASE_URL
    if LLM_BASE_URL.endswith("/v1"):
        return LLM_BASE_URL + "/chat/completions"
    return LLM_BASE_URL + "/v1/chat/completions"


def build_system_prompt() -> str:
    parts: list[str] = []
    if PERSONA_FILE.is_file():
        persona = PERSONA_FILE.read_text(encoding="utf-8", errors="ignore").strip()
        if persona:
            parts.append(persona)
    parts.append(VOICE_STYLE_PROMPT)
    if MEMORY_FILE:
        mem_path = Path(MEMORY_FILE)
        if mem_path.is_file():
            tail = mem_path.read_text(encoding="utf-8", errors="ignore")[-3000:].strip()
            if tail:
                parts.append(f"【近期本地记录参考】\n{tail}")
    return "\n\n".join(parts)


def clean_spoken_reply(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"[*_`#]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_history(session_id: str) -> list[dict[str, str]]:
    if session_id in SESSIONS:
        SESSIONS.move_to_end(session_id)
        return SESSIONS[session_id]
    history: list[dict[str, str]] = []
    SESSIONS[session_id] = history
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.popitem(last=False)
    return history


def check_auth(request: web.Request) -> bool:
    if not ADAPTER_TOKEN:
        return True
    auth = request.headers.get("Authorization", "")
    return auth == f"Bearer {ADAPTER_TOKEN}"


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "model_configured": bool(LLM_BASE_URL and LLM_API_KEY and LLM_MODEL)})


async def handle_event(request: web.Request) -> web.Response:
    if not check_auth(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        data = await request.json()
    except Exception:
        data = {}
    kind = data.get("type", "")
    sid = str(data.get("call_session_id") or "")
    if kind == "call_end" and sid:
        SESSIONS.pop(sid, None)
    return web.json_response({"ok": True})


async def handle_turn(request: web.Request) -> web.Response:
    if not check_auth(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    data = await request.json()
    sid = str(data.get("call_session_id") or "default")
    transcript = str(data.get("transcript") or "").strip()
    observation = str(data.get("observation") or "").strip()
    if not transcript:
        return web.json_response({"reply": ""})

    if not (LLM_BASE_URL and LLM_API_KEY and LLM_MODEL):
        return web.json_response({"reply": "模型接口还没填好，你去检查一下服务器配置再打给我。"})

    history = get_history(sid)
    user_content = transcript if not observation else f"[画面参考：{observation}]\n{transcript}"
    messages = [{"role": "system", "content": build_system_prompt()}]
    messages.extend(history[-(HISTORY_TURNS * 2) :])
    messages.append({"role": "user", "content": user_content})

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
    }

    http: aiohttp.ClientSession = request.app["http"]
    try:
        async with http.post(
            build_chat_url(),
            headers=headers,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=60),
        ) as resp:
            if resp.status != 200:
                return web.json_response({"error": f"LLM failed ({resp.status})"}, status=502)
            body = await resp.json(content_type=None)
    except Exception as exc:
        return web.json_response({"error": str(exc)}, status=502)

    choices = body.get("choices") or []
    raw_reply = ""
    if choices:
        raw_reply = str((choices[0].get("message") or {}).get("content") or "")
    reply = clean_spoken_reply(raw_reply)
    if reply:
        history.append({"role": "user", "content": user_content})
        history.append({"role": "assistant", "content": reply})
        if len(history) > HISTORY_TURNS * 2:
            del history[: len(history) - HISTORY_TURNS * 2]
    return web.json_response({"reply": reply})


async def on_startup(app: web.Application) -> None:
    app["http"] = aiohttp.ClientSession()


async def on_cleanup(app: web.Application) -> None:
    await app["http"].close()


def create_app() -> web.Application:
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/health", handle_health)
    app.router.add_post("/event", handle_event)
    app.router.add_post("/turn", handle_turn)
    return app


if __name__ == "__main__":
    web.run_app(create_app(), host=ADAPTER_HOST, port=ADAPTER_PORT)
