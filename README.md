# PaiVoice Self-Hosted Call Kit

Personal, non-commercial self-hosting kit built on top of [`tianyupaipai-cmd/pai-voice`](https://github.com/tianyupaipai-cmd/pai-voice) (PolyForm Noncommercial 1.0.0).

## Included

- `server.py`: Extended PaiVoice realtime WebSocket core supporting SiliconFlow / OpenAI-compatible ASR endpoints, configurable ElevenLabs models, `.env` autoloading, and WebSocket query token verification.
- `adapter.py`: Lightweight HTTP VoiceAdapter connecting PaiVoice turns to any OpenAI-compatible Chat Completions API with per-call session history, custom local `persona.txt`, and optional local memory tail context.
- `web/index.html`: Mobile & iOS Safari PWA-friendly call UI wrapping upstream `voice-call.js`.
- `setup.sh`: One-shot setup script that clones upstream `pai-voice`, prepares the Python venv, copies `vision.py` and `voice-call.js`, creates `.env`, and installs systemd services.

## License & Privacy

Upstream `pai-voice` is licensed under PolyForm Noncommercial 1.0.0 (personal non-commercial use only).
Never commit `.env`, API keys, voice IDs, private prompts, or recordings to any repository.
