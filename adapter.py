#!/usr/bin/env python3
"""Lightweight HTTP VoiceAdapter for PaiVoice -> OpenAI-compatible Chat Completions API.

Features:
- Per-call rolling conversation history
- Local persistent call memory (call_memories.md) + optional external memory file (e.g. daily.md)
- Optional Ombre-Brain (OB) MCP memory recall & post-call summary sync so other chat windows remember calls
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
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
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "260"))

PERSONA_FILE = Path(os.getenv("PERSONA_FILE", str(BASE_DIR / "persona.txt")))
MEMORY_FILE = os.getenv("MEMORY_FILE", "").strip()
CALL_MEMORIES_FILE = Path(os.getenv("CALL_MEMORIES_FILE", str(BASE_DIR / "call_memories.md")))
CALL_LOGS_DIR = Path(os.getenv("CALL_LOGS_DIR", str(BASE_DIR / "call_logs")))
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", "24"))
MAX_SESSIONS = 32

# Optional Ombre-Brain / MCP sync endpoint (e.g. http://127.0.0.1:18001/mcp or path-token URL)
OB_MCP_URL = os.getenv("OB_MCP_URL", "").strip()
OB_API_KEY = os.getenv("OB_API_KEY", "").strip()

VOICE_STYLE_PROMPT = (
    "【实时语音通话规则】你现在正在和对方实时语音通话。"
    "请直接用自然、口语化的中文回复，像真人在耳边打电话一样，第一句尽量简短自然以减少等待感。"
    "每次回复控制在两到三句以内，不要使用 Markdown 格式、列表编号、代码块、星号、括号里的动作描写或任何方括号音效标签。"
)

SESSIONS: OrderedDict[str, list[dict[str, str]]] = OrderedDict()
CALL_CONTEXT_CACHE: dict[str, str] = {}


def now_str() -> str:
    tz = dt.timezone(dt.timedelta(hours=8))
    return dt.datetime.now(tz).strftime("%Y-%m-%d %H:%M")


def build_chat_url() -> str:
    if not LLM_BASE_URL:
        raise RuntimeError("LLM_BASE_URL is not configured")
    if LLM_BASE_URL.endswith("/chat/completions"):
        return LLM_BASE_URL
    if LLM_BASE_URL.endswith("/v1"):
        return LLM_BASE_URL + "/chat/completions"
    return LLM_BASE_URL + "/v1/chat/completions"


async def call_ob_mcp(http: aiohttp.ClientSession, tool_name: str, arguments: dict) -> str:
    """Invoke a JSON-RPC MCP tool on local Ombre-Brain if OB_MCP_URL is configured."""
    if not OB_MCP_URL:
        return ""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if OB_API_KEY:
        headers["Authorization"] = f"Bearer {OB_API_KEY}"
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    try:
        async with http.post(
            OB_MCP_URL,
            headers=headers,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=12),
        ) as resp:
            if resp.status != 200:
                return ""
            raw = await resp.text()
            data = None
            if raw.lstrip().startswith("{"):
                data = json.loads(raw)
            else:
                for line in raw.splitlines():
                    if line.startswith("data:"):
                        chunk = line[5:].strip()
                        if chunk.startswith("{"):
                            data = json.loads(chunk)
                            break
            if not data:
                return ""
            content = (data.get("result") or {}).get("content") or []
            texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("text")]
            return "\n".join(texts).strip()
    except Exception:
        return ""


def build_system_prompt(sid: str) -> str:
    parts: list[str] = []
    if PERSONA_FILE.is_file():
        persona = PERSONA_FILE.read_text(encoding="utf-8", errors="ignore").strip()
        if persona:
            parts.append(persona)
    parts.append(VOICE_STYLE_PROMPT)

    ob_mem = CALL_CONTEXT_CACHE.get(sid, "").strip()
    if ob_mem:
        parts.append(f"【长期记忆参考】\n{ob_mem[:2400]}")

    if CALL_MEMORIES_FILE.is_file():
        recent = CALL_MEMORIES_FILE.read_text(encoding="utf-8", errors="ignore")[-2200:].strip()
        if recent:
            parts.append(f"【最近几次通话记录】\n{recent}")

    if MEMORY_FILE:
        mem_path = Path(MEMORY_FILE)
        if mem_path.is_file():
            tail = mem_path.read_text(encoding="utf-8", errors="ignore")[-2200:].strip()
            if tail:
                parts.append(f"【近期日常记录参考】\n{tail}")
    return "\n\n".join(parts)


def clean_spoken_reply(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"\[[^\]]{1,30}\]", "", text)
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
        old_sid, _ = SESSIONS.popitem(last=False)
        CALL_CONTEXT_CACHE.pop(old_sid, None)
    return history


def check_auth(request: web.Request) -> bool:
    if not ADAPTER_TOKEN:
        return True
    auth = request.headers.get("Authorization", "")
    return auth == f"Bearer {ADAPTER_TOKEN}"


async def summarize_and_archive(http: aiohttp.ClientSession, sid: str, history: list[dict[str, str]]) -> None:
    if not history:
        return
    stamp = now_str()
    try:
        CALL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_file = CALL_LOGS_DIR / f"{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{sid[:8]}.txt"
        lines = [f"{'她' if m['role'] == 'user' else '我'}：{m['content']}" for m in history]
        transcript_text = "\n".join(lines)
        log_file.write_text(f"# 语音通话 {stamp}\n\n{transcript_text}\n", encoding="utf-8")
    except OSError:
        transcript_text = "\n".join(f"{m['role']}: {m['content']}" for m in history)

    summary = ""
    if LLM_BASE_URL and LLM_API_KEY and LLM_MODEL:
        prompt = (
            "请用两到三句简明、温暖的中文，总结下面这通语音通话里聊到的重点、对方当时的情绪以及达成的约定，"
            "以供后续对话回忆（不要编造未提及的细节）：\n\n"
            + transcript_text[-4000:]
        )
        headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
        payload = {
            "model": LLM_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.4,
            "max_tokens": 240,
        }
        try:
            async with http.post(
                build_chat_url(),
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if resp.status == 200:
                    body = await resp.json(content_type=None)
                    choices = body.get("choices") or []
                    if choices:
                        summary = clean_spoken_reply(str((choices[0].get("message") or {}).get("content") or ""))
        except Exception:
            pass

    if not summary:
        first_user = next((m["content"] for m in history if m["role"] == "user"), "")
        summary = f"通话共 {len(history) // 2} 轮，聊起：{first_user[:80]}"

    entry = f"- [{stamp}] {summary}\n"
    try:
        with CALL_MEMORIES_FILE.open("a", encoding="utf-8") as f:
            f.write(entry)
    except OSError:
        pass

    if OB_MCP_URL:
        await call_ob_mcp(
            http,
            "hold",
            {
                "content": f"语音通话记录（{stamp}）：{summary}",
                "meaning": "通过 PaiVoice 实时通话产生的对话记录，供文字聊天与下次通话保持连贯记忆。",
                "tags": ["语音通话", "PaiVoice"],
            },
        )


async def preload_ob_context(http: aiohttp.ClientSession, sid: str) -> None:
    if not OB_MCP_URL:
        return
    mem = await call_ob_mcp(http, "breath", {"query": "最近日常 状态 语音通话"})
    if mem:
        CALL_CONTEXT_CACHE[sid] = mem


async def handle_health(request: web.Request) -> web.Response:
    return web.json_response(
        {
            "ok": True,
            "model_configured": bool(LLM_BASE_URL and LLM_API_KEY and LLM_MODEL),
            "ob_sync_configured": bool(OB_MCP_URL),
        }
    )


async def handle_event(request: web.Request) -> web.Response:
    if not check_auth(request):
        return web.json_response({"error": "unauthorized"}, status=401)
    try:
        data = await request.json()
    except Exception:
        data = {}
    kind = data.get("type", "")
    sid = str(data.get("call_session_id") or "")
    http: aiohttp.ClientSession = request.app["http"]
    if kind == "call_start" and sid and OB_MCP_URL:
        asyncio.create_task(preload_ob_context(http, sid))
    elif kind == "call_end" and sid:
        hist = SESSIONS.pop(sid, [])
        CALL_CONTEXT_CACHE.pop(sid, None)
        if hist:
            asyncio.create_task(summarize_and_archive(http, sid, hist))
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
        return web.json_response({"reply": "模型接口还没填好，先检查一下服务器配置吧。"})

    history = get_history(sid)
    user_content = transcript if not observation else f"[画面参考：{observation}]\n{transcript}"
    messages = [{"role": "system", "content": build_system_prompt(sid)}]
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
