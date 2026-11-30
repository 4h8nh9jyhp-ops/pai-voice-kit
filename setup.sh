#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$APP_DIR"

echo "[1/5] Syncing upstream PaiVoice..."
if [ ! -d "$APP_DIR/upstream/.git" ]; then
  git clone --depth 1 https://github.com/tianyupaipai-cmd/pai-voice.git "$APP_DIR/upstream"
else
  git -C "$APP_DIR/upstream" pull --ff-only
fi

echo "[2/5] Copying upstream vision.py and voice-call.js..."
cp "$APP_DIR/upstream/packages/realtime-core/vision.py" "$APP_DIR/vision.py"
mkdir -p "$APP_DIR/web"
cp "$APP_DIR/upstream/packages/web-client/voice-call.js" "$APP_DIR/web/voice-call.js"

echo "[3/5] Preparing Python virtualenv..."
if [ ! -d "$APP_DIR/.venv" ]; then
  python3 -m venv "$APP_DIR/.venv"
fi
"$APP_DIR/.venv/bin/pip" install --upgrade pip >/dev/null
"$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/upstream/packages/realtime-core/requirements.txt"

echo "[4/5] Preparing .env and persona.txt..."
if [ ! -f "$APP_DIR/.env" ]; then
  cp "$APP_DIR/.env.example" "$APP_DIR/.env"
  RAND_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(12))')"
  RAND_ADAPTER="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
  sed -i "s|^PAIVOICE_TOKEN=.*|PAIVOICE_TOKEN=${RAND_TOKEN}|" "$APP_DIR/.env"
  sed -i "s|^PAIVOICE_ADAPTER_TOKEN=.*|PAIVOICE_ADAPTER_TOKEN=${RAND_ADAPTER}|" "$APP_DIR/.env"
  chmod 600 "$APP_DIR/.env"
  echo "Generated .env with random access token: ${RAND_TOKEN}"
fi

if [ ! -f "$APP_DIR/persona.txt" ]; then
  cat > "$APP_DIR/persona.txt" <<'EOF'
在这里写你希望电话里对方是谁、怎么称呼你、平时说话是什么语气。
保存后立刻生效，不需要重启服务。
EOF
fi

echo "[5/5] Installing systemd services..."
cat > /etc/systemd/system/paivoice-adapter.service <<EOF
[Unit]
Description=PaiVoice LLM Adapter
After=network.target

[Service]
Type=simple
WorkingDirectory=${APP_DIR}
ExecStart=${APP_DIR}/.venv/bin/python ${APP_DIR}/adapter.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

cat > /etc/systemd/system/paivoice-core.service <<EOF
[Unit]
Description=PaiVoice Realtime Core
After=network.target paivoice-adapter.service

[Service]
Type=simple
WorkingDirectory=${APP_DIR}
ExecStart=${APP_DIR}/.venv/bin/python ${APP_DIR}/server.py
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable paivoice-adapter paivoice-core

echo ""
echo "Setup complete! Next steps:"
echo "  1) Edit ${APP_DIR}/.env (fill ASR/TTS/LLM keys and voice ID)"
echo "  2) Edit ${APP_DIR}/persona.txt"
echo "  3) Run: systemctl restart paivoice-adapter paivoice-core"
